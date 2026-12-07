"""
Data loader for Alibaba cluster traces v2018
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from pathlib import Path

# Alibaba cluster-trace-v2018 column schemas (CSVs ship without headers)
BATCH_TASK_COLUMNS = [
    'task_name', 'instance_num', 'job_name', 'task_type',
    'status', 'start_time', 'end_time', 'plan_cpu', 'plan_mem',
]

MACHINE_META_COLUMNS = [
    'machine_id', 'time_stamp', 'failure_domain_1', 'failure_domain_2',
    'cpu_num', 'mem_size', 'status',
]

MACHINE_USAGE_COLUMNS = [
    'machine_id', 'time_stamp', 'cpu_util_percent', 'mem_util_percent',
    'mem_gps', 'mkpi', 'net_in', 'net_out', 'disk_io_percent',
]

CONTAINER_META_COLUMNS = [
    'container_id', 'machine_id', 'time_stamp', 'app_du',
    'status', 'cpu_request', 'cpu_limit', 'mem_size',
]

BATCH_INSTANCE_COLUMNS = [
    'instance_name', 'task_name', 'job_name', 'task_type',
    'status', 'start_time', 'end_time', 'machine_id',
    'seq_no', 'total_seq_no', 'cpu_avg', 'cpu_max', 'mem_avg', 'mem_max',
]

CONTAINER_USAGE_COLUMNS = [
    'container_id', 'machine_id', 'time_stamp', 'cpu_util_percent',
    'mem_util_percent', 'cpi', 'mem_gps', 'mpki',
    'net_in', 'net_out', 'disk_io_percent',
]


class AlibabaTraceLoader:
    """Load and preprocess Alibaba v2018 cluster traces."""
    
    def __init__(self, trace_path: str = "data/alibaba_traces/"):
        self.trace_path = Path(trace_path)
        self.task_events = None
        self.container_events = None
        self.machine_attributes = None

    def _resolve_trace_file(self, candidates: List[str], label: str) -> Optional[Path]:
        """Resolve the first existing CSV file from a list of candidate basenames."""
        for name in candidates:
            clean_name = name[:-4] if name.lower().endswith('.csv') else name
            candidate_path = self.trace_path / f"{clean_name}.csv"
            if candidate_path.exists():
                print(f"Using {label} file: {candidate_path.name}")
                return candidate_path
        return None
    
    def load_traces(self,
                   task_file: Optional[str] = None,
                   container_file: Optional[str] = None,
                   machine_file: Optional[str] = None,
                   sample_size: Optional[int] = None) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Load Alibaba traces from CSV files.
        
        Args:
            task_file: Optional task events file basename (without .csv)
            container_file: Optional container events file basename (without .csv)
            machine_file: Optional machine attributes file basename (without .csv)
            sample_size: If specified, sample this many events
        
        Returns:
            Tuple of (task_events, container_events, machine_attributes) DataFrames
        """
        task_candidates = [task_file] if task_file else []
        task_candidates.extend(['batch_task', 'task_events'])
        task_path = self._resolve_trace_file(task_candidates, 'task events')
        read_limit = sample_size if sample_size and sample_size > 0 else None

        if task_path is not None:
            print(f"Loading task events from {task_path}...")
            self.task_events = pd.read_csv(
                task_path, header=None, names=BATCH_TASK_COLUMNS, nrows=read_limit,
            )
            print(f"Loaded {len(self.task_events)} task events")
        
        container_candidates = [container_file] if container_file else []
        container_candidates.extend(['container_usage', 'container_events'])
        container_path = self._resolve_trace_file(container_candidates, 'container events')
        if container_path is not None:
            print(f"Loading container events from {container_path}...")
            self.container_events = pd.read_csv(
                container_path, header=None, names=CONTAINER_USAGE_COLUMNS, nrows=read_limit,
            )
            print(f"Loaded {len(self.container_events)} container events")
        
        machine_candidates = [machine_file] if machine_file else []
        machine_candidates.extend(['machine_meta', 'machine_attributes'])
        machine_path = self._resolve_trace_file(machine_candidates, 'machine attributes')
        if machine_path is not None:
            print(f"Loading machine attributes from {machine_path}...")
            self.machine_attributes = pd.read_csv(
                machine_path, header=None, names=MACHINE_META_COLUMNS, nrows=read_limit,
            )
            print(f"Loaded {len(self.machine_attributes)} machine records")
        
        return self.task_events, self.container_events, self.machine_attributes
    
    def preprocess_traces(self) -> Dict[str, pd.DataFrame]:
        """Preprocess and align traces for simulator."""
        processed = {}
        
        if self.task_events is not None:
            task_data = self.task_events.copy()
            # Convert timestamps from seconds to datetime for analysis
            task_data['start_time'] = pd.to_numeric(task_data['start_time'], errors='coerce')
            task_data['end_time'] = pd.to_numeric(task_data['end_time'], errors='coerce')
            task_data['plan_cpu'] = pd.to_numeric(task_data['plan_cpu'], errors='coerce')
            task_data['plan_mem'] = pd.to_numeric(task_data['plan_mem'], errors='coerce')
            processed['tasks'] = task_data
        
        if self.container_events is not None:
            container_data = self.container_events.copy()
            container_data['time_stamp'] = pd.to_numeric(container_data['time_stamp'], errors='coerce')
            processed['containers'] = container_data
        
        if self.machine_attributes is not None:
            processed['machines'] = self.machine_attributes.copy()
        
        return processed

    def prepare_trace_workload(self) -> Optional[np.ndarray]:
        """
        Extract simulator-ready workload array from loaded task traces.

        Returns:
            numpy array of shape (N, 3) with columns [cpu_request, memory_request, duration]
            in simulator resource units, or None if no task data loaded.
            cpu_request is in CPU cores, memory_request in MB, duration in timesteps.
        """
        if self.task_events is None:
            return None

        df = self.task_events.copy()

        # Ensure numeric types
        for col in ('start_time', 'end_time', 'plan_cpu', 'plan_mem'):
            df[col] = pd.to_numeric(df[col], errors='coerce')

        # Keep only terminated tasks with valid resource fields
        df = df[df['status'] == 'Terminated'].dropna(subset=['plan_cpu', 'plan_mem', 'start_time', 'end_time'])

        # Alibaba schema: plan_cpu is in units where 100 = 1 core
        df['cpu_request'] = (df['plan_cpu'] / 100.0).clip(lower=0.1)

        # plan_mem is a normalised fraction of machine memory; scale to MB
        # Using 16384 MB as reference (conservative for edge nodes)
        df['memory_request'] = (df['plan_mem'] * 16384.0).clip(lower=256.0)

        # Duration in seconds; clip to at least 1 second
        df['duration'] = (df['end_time'] - df['start_time']).clip(lower=1.0)

        workload = df[['cpu_request', 'memory_request', 'duration']].to_numpy(dtype=np.float64)
        print(f"[OK] Prepared trace workload: {len(workload)} tasks "
              f"(cpu {workload[:,0].mean():.2f}±{workload[:,0].std():.2f} cores, "
              f"mem {workload[:,1].mean():.0f}±{workload[:,1].std():.0f} MB)")
        return workload

    def prepare_machine_topology(self, mem_per_unit_mb: float = 655.36) -> Optional[np.ndarray]:
        """
        Extract per-machine hardware profiles from machine_meta.csv.

        Returns an (M, 2) float64 array where each row is
        [cpu_capacity_cores, memory_capacity_mb] for one unique physical machine.

        Args:
            mem_per_unit_mb: Conversion factor from Alibaba normalized mem_size
                             (0-100 scale) to MB.  Default 655.36 maps the
                             observed value of 100 to 65,536 MB, keeping memory
                             consistent with the task-demand reference frame used
                             in prepare_trace_workload().
        """
        if self.machine_attributes is None:
            print("[!] machine_attributes not loaded; call load_traces() first.")
            return None

        df = self.machine_attributes.copy()
        df['cpu_num'] = pd.to_numeric(df['cpu_num'], errors='coerce')
        df['mem_size'] = pd.to_numeric(df['mem_size'], errors='coerce')
        df = df.dropna(subset=['cpu_num', 'mem_size'])
        df = df[df['cpu_num'] > 0]

        # One record per physical machine (multiple time-stamp rows may exist)
        df = df.drop_duplicates(subset=['machine_id'])

        cpu_col = df['cpu_num'].to_numpy(dtype=np.float64)
        mem_col = (df['mem_size'] * mem_per_unit_mb).to_numpy(dtype=np.float64)

        topology = np.column_stack([cpu_col, mem_col])
        print(f"[OK] Prepared machine topology: {len(topology)} unique machines "
              f"(cpu {topology[:,0].mean():.1f} cores, "
              f"mem {topology[:,1].mean():.0f} MB each)")
        return topology

    def generate_synthetic_traces(self, 
                                 num_tasks: int = 1000,
                                 num_machines: int = 50,
                                 duration_hours: int = 1) -> Dict[str, pd.DataFrame]:
        """
        Generate synthetic traces similar to Alibaba format for testing.
        
        Args:
            num_tasks: Number of tasks to generate
            num_machines: Number of machines
            duration_hours: Simulation duration in hours
        
        Returns:
            Dictionary with synthetic traces
        """
        np.random.seed(42)
        
        # Generate task events
        task_ids = np.arange(num_tasks)
        timestamps = np.sort(np.random.uniform(0, duration_hours * 3600, num_tasks))
        cpu_requests = np.random.uniform(0.1, 4.0, num_tasks)  # CPU cores
        memory_requests = np.random.uniform(256, 4096, num_tasks)  # MB
        duration = np.random.exponential(300, num_tasks)  # task duration in seconds
        
        tasks = pd.DataFrame({
            'task_id': task_ids,
            'timestamp': timestamps,
            'cpu_request': cpu_requests,
            'memory_request': memory_requests,
            'duration': np.abs(duration),
            'priority': np.random.randint(0, 10, num_tasks),
        })
        
        # Generate machine attributes
        machine_ids = np.arange(num_machines)
        cpu_capacities = np.full(num_machines, 32.0)  # CPU cores per machine
        memory_capacities = np.full(num_machines, 65536)  # MB per machine
        
        machines = pd.DataFrame({
            'machine_id': machine_ids,
            'cpu_capacity': cpu_capacities,
            'memory_capacity': memory_capacities,
            'machine_type': np.random.choice(['edge', 'fog', 'cloud'], num_machines),
        })
        
        # Generate container events (derived from tasks)
        num_containers = int(num_tasks * 0.7)
        container_ids = np.arange(num_containers)
        container_task_ids = np.random.choice(task_ids, num_containers, replace=True)
        
        containers = pd.DataFrame({
            'container_id': container_ids,
            'task_id': container_task_ids,
            'machine_id': np.random.choice(machine_ids, num_containers),
            'cpu_allocation': np.random.uniform(0.1, 2.0, num_containers),
            'memory_allocation': np.random.uniform(256, 2048, num_containers),
            'start_time': np.random.uniform(0, duration_hours * 3600, num_containers),
            'end_time': np.random.uniform(300, duration_hours * 3600, num_containers),
        })
        
        return {
            'tasks': tasks,
            'machines': machines,
            'containers': containers,
        }
    
    def extract_workload_patterns(self, container_events: pd.DataFrame, 
                                 window_size: int = 300) -> pd.DataFrame:
        """
        Extract temporal workload patterns from container events.
        
        Args:
            container_events: DataFrame of container events
            window_size: Time window in seconds for aggregation
        
        Returns:
            DataFrame with aggregated workload metrics
        """
        # Group by time windows
        container_events['time_window'] = (
            container_events.get('start_time', 0) // window_size
        ).astype(int)
        
        # Aggregate metrics
        workload_patterns = container_events.groupby('time_window').agg({
            'cpu_allocation': ['mean', 'std', 'sum', 'max'],
            'memory_allocation': ['mean', 'std', 'sum', 'max'],
            'container_id': 'count',  # number of containers
        }).reset_index()
        
        workload_patterns.columns = [
            'time_window',
            'cpu_mean', 'cpu_std', 'cpu_sum', 'cpu_max',
            'mem_mean', 'mem_std', 'mem_sum', 'mem_max',
            'num_containers',
        ]
        
        return workload_patterns


def create_simulator_dataset(loader: AlibabaTraceLoader,
                            output_dir: str = "data/processed/",
                            sample_size: Optional[int] = None) -> Dict[str, pd.DataFrame]:
    """
    Create a consolidated dataset for the simulator.
    
    Args:
        loader: Initialized AlibabaTraceLoader
        output_dir: Output directory for processed data
        sample_size: Optional maximum rows to load from each raw trace CSV
    
    Returns:
        Dictionary of processed datasets
    """
    dataset = {}
    
    # Load or generate traces
    if any((Path(loader.trace_path) / f"{f}.csv").exists()
           for f in ['batch_task', 'task_events', 'container_usage', 'container_events', 'machine_meta', 'machine_attributes']):
        task_events, container_events, machine_attrs = loader.load_traces(sample_size=sample_size)
    else:
        print("Trace files not found. Generating synthetic traces...")
        synthetic = loader.generate_synthetic_traces()
        task_events = synthetic['tasks']
        container_events = synthetic['containers']
        machine_attrs = synthetic['machines']
    
    dataset['tasks'] = task_events
    dataset['containers'] = container_events
    dataset['machines'] = machine_attrs

    # Prepare simulator-ready workload array from task traces
    workload = loader.prepare_trace_workload()
    if workload is not None:
        dataset['trace_workload'] = workload
        np.save(Path(output_dir) / 'trace_workload.npy', workload)
        print(f"Saved trace_workload.npy ({len(workload)} tasks)")

    # Prepare machine topology array from machine_meta
    topology = loader.prepare_machine_topology()
    if topology is not None:
        dataset['machine_topology'] = topology
        np.save(Path(output_dir) / 'machine_topology.npy', topology)
        print(f"Saved machine_topology.npy ({len(topology)} machines)")
    
    # Save processed data
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    for name, df in dataset.items():
        if df is not None:
            output_path = Path(output_dir) / f"{name}_processed.csv"
            df.to_csv(output_path, index=False)
            print(f"Saved {name} to {output_path}")
    
    return dataset
