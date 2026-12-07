"""
Digital Twin Model for edge cluster environment prediction.

Twin training  Three defects of the original implementation are fixed:

    (a) `num_layers` was never passed from DigitalTwin to LSTMDynamicsModel, so
        the specified three-layer LSTM (hidden dimension 192) ran with the
        constructor default of **two** layers.
    (b) All `prediction_horizon` heads were trained against the same target,
        `s_{k+1}` tiled across the horizon axis (`np.tile` in
        the original trajectory trainer). The "five-step-ahead forecast" was
        therefore five copies of a one-step forecast, and the horizon-spread
        uncertainty estimate converged to zero - which is why the confidence
        gate was open on 87-91% of steps. Head h is now trained against s_{k+h}
        (see `train_twin_multistep` in src/runner_revised.py).
    (c) The input sequence length was 1, so the recurrent model had no temporal
        context to exploit. A window of `seq_len` states is now supplied.

Forecast ablations  PersistenceTwin and OracleTwin implement the same `predict` interface as DigitalTwin, so the
    planner can be run unchanged on a trivial forecast and on a perfect one.
    This is the experiment that separates the learned twin's contribution from
    the planner's, which a no-planning ablation cannot do.
"""
import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Tuple, Optional, List
from torch.utils.data import DataLoader, TensorDataset


class TransformerDynamicsModel(nn.Module):
    """Transformer-based model for predicting cluster dynamics."""
    
    def __init__(self, 
                 input_dim: int = 64,
                 hidden_dim: int = 128,
                 output_dim: int = 64,
                 num_layers: int = 3,
                 num_heads: int = 8,
                 dropout: float = 0.1,
                 prediction_horizon: int = 5):
        """
        Initialize Transformer dynamics model.
        
        Args:
            input_dim: Dimension of input state
            hidden_dim: Hidden layer dimension
            output_dim: Output dimension (predicted state)
            num_layers: Number of transformer layers
            num_heads: Number of attention heads
            dropout: Dropout probability
            prediction_horizon: Number of steps to predict ahead
        """
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.prediction_horizon = prediction_horizon
        
        # Input projection
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True,
            activation='relu'
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Output projection heads
        # Multi-step ahead predictions
        self.output_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Linear(hidden_dim // 2, output_dim)
            )
            for _ in range(prediction_horizon)
        ])
    
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input state sequence [batch_size, seq_len, input_dim]
            mask: Optional attention mask
        
        Returns:
            Predicted states [batch_size, prediction_horizon, output_dim]
        """
        batch_size = x.shape[0]
        
        # Project input
        x_proj = self.input_proj(x)
        
        # Transformer encoding
        encoded = self.transformer(x_proj, src_key_padding_mask=mask)
        
        # Use last token for prediction
        last_token = encoded[:, -1, :]
        
        # Multi-step predictions
        predictions = []
        for head in self.output_heads:
            pred = head(last_token)
            predictions.append(pred)
        
        output = torch.stack(predictions, dim=1)  # [batch_size, prediction_horizon, output_dim]
        
        return output


class LSTMDynamicsModel(nn.Module):
    """LSTM-based model for predicting cluster dynamics."""
    
    def __init__(self,
                 input_dim: int = 64,
                 hidden_dim: int = 128,
                 output_dim: int = 64,
                 num_layers: int = 3,
                 dropout: float = 0.1,
                 prediction_horizon: int = 5):
        """Initialize LSTM dynamics model."""
        super().__init__()
        self.hidden_dim = hidden_dim
        self.prediction_horizon = prediction_horizon
        
        # LSTM encoder
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )
        
        # Multi-step prediction heads
        self.output_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Linear(hidden_dim // 2, output_dim)
            )
            for _ in range(prediction_horizon)
        ])
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input sequence [batch_size, seq_len, input_dim]
        
        Returns:
            Predictions [batch_size, prediction_horizon, output_dim]
        """
        # LSTM encoding
        _, (h_n, _) = self.lstm(x)
        last_hidden = h_n[-1]  # [batch_size, hidden_dim]
        
        # Multi-step predictions
        predictions = []
        for head in self.output_heads:
            pred = head(last_hidden)
            predictions.append(pred)
        
        output = torch.stack(predictions, dim=1)  # [batch_size, prediction_horizon, output_dim]
        
        return output


class DigitalTwin:
    """Digital twin that learns and predicts system dynamics."""
    
    def __init__(self,
                 model_type: str = "transformer",
                 input_dim: int = 64,
                 hidden_dim: int = 128,
                 output_dim: int = 64,
                 prediction_horizon: int = 5,
                 num_layers: int = 3,
                 seq_len: int = 10,
                 learning_rate: float = 1e-3,
                 weight_decay: float = 1e-5,
                 max_grad_norm: float = 1.0,
                 total_train_steps: int = 0,
                 device: Optional[str] = None):
        """
        Initialize digital twin.
        
        Args:
            model_type: Type of model ("transformer" or "lstm")
            input_dim: Input state dimension
            hidden_dim: Hidden layer dimension
            output_dim: Output dimension
            prediction_horizon: Steps to predict ahead
            num_layers: Recurrent/transformer depth
            seq_len: Length of the input state window
            learning_rate: Learning rate
            weight_decay: L2 regularization strength
            max_grad_norm: Maximum gradient norm for clipping
            total_train_steps: Expected total training steps for LR scheduling (0=no scheduling)
            device: Device to use (cpu or cuda)
        """
        self.model_type = model_type
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.prediction_horizon = prediction_horizon
        self.num_layers = num_layers
        self.seq_len = seq_len
        self.max_grad_norm = max_grad_norm
        
        # Initialize model
        if model_type == "transformer":
            self.model = TransformerDynamicsModel(
                input_dim=input_dim,
                hidden_dim=hidden_dim,
                output_dim=output_dim,
                num_layers=num_layers,          # passed explicitly, not defaulted
                prediction_horizon=prediction_horizon
            )
        elif model_type == "lstm":
            self.model = LSTMDynamicsModel(
                input_dim=input_dim,
                hidden_dim=hidden_dim,
                output_dim=output_dim,
                num_layers=num_layers,          # passed explicitly, not defaulted
                prediction_horizon=prediction_horizon
            )
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        self.model.to(self.device)
        
        # Optimizer with weight decay and loss
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        self.loss_fn = nn.MSELoss()
        
        # Cosine LR scheduler
        self._scheduler = None
        if total_train_steps > 0:
            self._scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=total_train_steps, eta_min=learning_rate * 0.1
            )
        
        # Training history
        self.train_losses = []
        self.val_losses = []
    
    def train_on_batch(self,
                      states: torch.Tensor,
                      next_states: torch.Tensor) -> float:
        """
        Train on a batch of state transitions.
        
        Args:
            states: Current states [batch_size, seq_len, state_dim]
            next_states: Future states [batch_size, horizon, state_dim]
        
        Returns:
            Loss value
        """
        self.model.train()
        states = states.to(self.device)
        next_states = next_states.to(self.device)
        
        self.optimizer.zero_grad()
        
        # Forward pass
        predictions = self.model(states)
        
        # Compute loss
        loss = self.loss_fn(predictions, next_states)
        
        # Backward pass
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
        self.optimizer.step()
        
        # Step LR scheduler
        if self._scheduler is not None:
            self._scheduler.step()
        
        return loss.item()
    
    def predict(self, state: np.ndarray) -> np.ndarray:
        """
        Predict future states.
        
        Args:
            state: Current state [state_dim] or [1, seq_len, state_dim]
        
        Returns:
            Predicted states [prediction_horizon, state_dim]
        """
        self.model.eval()
        
        with torch.no_grad():
            # Ensure correct shape
            if len(state.shape) == 1:
                state = np.expand_dims(np.expand_dims(state, 0), 0)
            elif len(state.shape) == 2:
                state = np.expand_dims(state, 0)
            
            state_tensor = torch.from_numpy(state).float().to(self.device)
            predictions = self.model(state_tensor)
            
            return predictions.cpu().numpy()[0]  # [prediction_horizon, output_dim]
    
    def predict_batch(self, states_batch: np.ndarray) -> np.ndarray:
        """
        Predict for a batch of states.
        
        Args:
            states_batch: Batch of states [batch_size, seq_len, state_dim]
        
        Returns:
            Predictions [batch_size, prediction_horizon, output_dim]
        """
        self.model.eval()
        
        with torch.no_grad():
            states_tensor = torch.from_numpy(states_batch).float().to(self.device)
            predictions = self.model(states_tensor)
            
            return predictions.cpu().numpy()
    
    def save(self, filepath: str) -> None:
        """Save model weights."""
        torch.save(self.model.state_dict(), filepath)
        print(f"Saved model to {filepath}")
    
    def load(self, filepath: str) -> None:
        """Load model weights."""
        self.model.load_state_dict(torch.load(filepath, map_location=self.device))
        print(f"Loaded model from {filepath}")


class PersistenceTwin:
    """Trivial forecaster: the next `horizon` states equal the last observed one.

    Persistence ablation. Dropping this in place of
    the learned twin keeps the planner and its scorer intact, so any performance
    that survives is attributable to the planner rather than to the forecast.
    """

    def __init__(self, prediction_horizon: int = 5):
        self.prediction_horizon = prediction_horizon
        self.model_type = "persistence"
        self.seq_len = 1
        self.train_losses: List[float] = []

    def predict(self, state: np.ndarray) -> np.ndarray:
        s = np.asarray(state, dtype=np.float32)
        if s.ndim == 3:
            s = s[0, -1]
        elif s.ndim == 2:
            s = s[-1]
        return np.tile(s[None, :], (self.prediction_horizon, 1))

    def train_on_batch(self, states, next_states) -> float:
        return 0.0

    def save(self, filepath: str) -> None:
        pass

    def load(self, filepath: str) -> None:
        pass


class OracleTwin:
    """Perfect forecaster, fed the realised future states by the runner.

    Oracle ablation. Brackets the learned twin between a trivial and a perfect forecast, so
    the value of forecast *accuracy* can be read off directly.
    """

    def __init__(self, prediction_horizon: int = 5):
        self.prediction_horizon = prediction_horizon
        self.model_type = "oracle"
        self.seq_len = 1
        self._future: Optional[np.ndarray] = None
        self.train_losses: List[float] = []

    def set_future(self, future_states: np.ndarray) -> None:
        """Runner supplies the true s_{k+1..k+H} before the planner is invoked."""
        self._future = np.asarray(future_states, dtype=np.float32)

    def predict(self, state: np.ndarray) -> np.ndarray:
        if self._future is not None and len(self._future) >= self.prediction_horizon:
            return self._future[:self.prediction_horizon]
        s = np.asarray(state, dtype=np.float32)
        if s.ndim == 3:
            s = s[0, -1]
        elif s.ndim == 2:
            s = s[-1]
        return np.tile(s[None, :], (self.prediction_horizon, 1))

    def train_on_batch(self, states, next_states) -> float:
        return 0.0

    def save(self, filepath: str) -> None:
        pass

    def load(self, filepath: str) -> None:
        pass


class PlanningModule:
    """Counterfactual planner: ranks feasible scheduling branches against forecasts.

    The original prototype scored four action *types* by multiplying the twin's
    forecast by hand-set constants (place x0.95, migrate x1.1 then x0.9, scale
    x0.85), applied to a learned embedding and never subjected to a sensitivity
    analysis.

    This planner separates the two things that were conflated:

      * the twin forecasts *exogenous* cluster evolution over the horizon;
      * `ClusterActionSpace.kpi_delta` computes the *endogenous* effect of each
        branch exactly, from the task's resource request and the target
        machine's free capacity.

    The branch score is the scorer applied to their sum. No fitted or
    hand-chosen effect constants remain; the only free parameters are the five
    scorer weights, which are reported and swept.
    """

    def __init__(self, digital_twin, action_space=None, num_actions: int = 4,
                 score_weights: Optional[Dict[str, float]] = None):
        self.digital_twin = digital_twin
        self.action_space = action_space
        self.num_actions = num_actions if action_space is None else action_space.n
        self.score_weights = score_weights

    def forecast_kpis(self, current_state: np.ndarray) -> np.ndarray:
        """Horizon-averaged KPI forecast from the twin."""
        pred = self.digital_twin.predict(current_state)
        pred = np.asarray(pred, dtype=np.float32)
        if pred.ndim == 1:
            pred = pred[None, :]
        return pred[:, :5].mean(axis=0)

    def rank_actions(self, env, current_state: np.ndarray,
                     feasible: Optional[List[int]] = None) -> List[Tuple[int, float]]:
        """Score every feasible branch; return (action, score) sorted best first."""
        from src.action_space import planner_score

        if self.action_space is None:
            raise ValueError("PlanningModule requires a ClusterActionSpace")

        mask = self.action_space.feasibility_mask(env)
        actions = feasible if feasible is not None else list(np.flatnonzero(mask))
        base = self.forecast_kpis(current_state)

        scored = []
        for a in actions:
            delta = self.action_space.kpi_delta(env, int(a))
            scored.append((int(a), planner_score(base + delta, self.score_weights)))
        scored.sort(key=lambda t: t[1], reverse=True)
        return scored

    def select_best_action(self, env, current_state: np.ndarray,
                           feasible: Optional[List[int]] = None) -> int:
        ranked = self.rank_actions(env, current_state, feasible)
        return ranked[0][0] if ranked else self.action_space.NOOP
