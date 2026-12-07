#!/usr/bin/env python3
"""check_invariants.py -- accounting and integrity checks on a run directory.

For every episode of every arm it verifies that:

  1. the episode return equals the reward summed term by term,
     alpha*bonus_steps - beta*sum(v_k) - gamma_r*sum(mig_k) + delta*sum(u_k),
     from the terms the simulator logged as it charged them (not
     reconstructed as a remainder);
  2. the migration term charges every migration: logged mig_k sum == count;
  3. the violation term charges every failure: logged v_k sum == sla_violations
     == late + unfinished-past-deadline + rejected;
  4. arrivals partition exactly: on time + failed + unresolved == arrived;
  5. no two learned arms are byte-identical (the defect that once made an
     ablation row a silent duplicate). Heuristics are excluded: on a light
     window two packing rules can legitimately make the same choices. Pairs
     expected to coincide can be allowed by name.

  python tools/check_invariants.py results/S1_headline
Exit 1 on any failure. A JSON report is written beside the run.
"""
import argparse, glob, hashlib, json, math, os, sys

W = dict(alpha=10.0, beta=5.0, gamma_r=2.0, delta=1.0)


def load_weights(run_dir):
    # a stage may override the reward weights; it records them in stage.json
    p = os.path.join(run_dir, 'stage.json')
    w = dict(W)
    if os.path.exists(p):
        try:
            w.update(json.load(open(p)).get('reward_weights') or {})
        except Exception:
            pass
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run_dir')
    ap.add_argument('--allow-identical', default='',
                    help='comma list of a+b pairs allowed to be identical')
    ap.add_argument('--tol', type=float, default=1e-3)
    a = ap.parse_args()
    w = load_weights(a.run_dir)
    allowed = {tuple(sorted(p.split('+'))) for p in a.allow_identical.split(',') if p}

    raws = sorted(glob.glob(os.path.join(a.run_dir, '**', 'scientific_all_seeds_raw.json'),
                            recursive=True))
    if not raws:
        print('[FAIL] no scientific_all_seeds_raw.json under', a.run_dir)
        return 1
    fails, n_ep, digests = [], 0, {}
    for rp in raws:
        tag = os.path.relpath(os.path.dirname(rp), a.run_dir)
        raw = json.load(open(rp))
        for seed, arms in raw.items():
            for arm, rec in arms.items():
                em = rec.get('episode_metrics', [])
                h = hashlib.sha256(json.dumps(em, sort_keys=True).encode()).hexdigest()
                digests.setdefault((tag, seed), {})[arm] = h
                for e in em:
                    n_ep += 1
                    where = '%s seed=%s %s ep=%s' % (tag, seed, arm, e.get('episode'))
                    need = ('ep_sla_bonus_steps', 'ep_v_sum', 'ep_mig_sum', 'ep_util_sum',
                            'tasks_failed', 'tasks_unresolved', 'partition_ok')
                    miss = [k for k in need if k not in e]
                    if miss:
                        fails.append('%s: not logged: %s (run predates the logged reward terms?)' % (where, miss))
                        continue
                    eq3 = (w['alpha'] * e['ep_sla_bonus_steps'] - w['beta'] * e['ep_v_sum']
                           - w['gamma_r'] * e['ep_mig_sum'] + w['delta'] * e['ep_util_sum'])
                    if not math.isclose(eq3, e['reward'], rel_tol=1e-6, abs_tol=a.tol):
                        fails.append('%s: return %.4f != reward terms %.4f'
                                     % (where, e['reward'], eq3))
                    if int(e['ep_mig_sum']) != int(e['migrations']):
                        fails.append('%s: charged %d migrations of %d'
                                     % (where, e['ep_mig_sum'], e['migrations']))
                    if int(e['ep_v_sum']) != int(e['sla_violations']):
                        fails.append('%s: charged %d violations of %d'
                                     % (where, e['ep_v_sum'], e['sla_violations']))
                    if int(e['tasks_failed']) != int(e['sla_violations']):
                        fails.append('%s: failed %d != sla_violations %d'
                                     % (where, e['tasks_failed'], e['sla_violations']))
                    part = (e.get('tasks_completed_on_time', 0) + e['tasks_failed']
                            + e['tasks_unresolved'])
                    if int(part) != int(e['tasks_arrived']) or not e['partition_ok']:
                        fails.append('%s: partition %d != arrived %d'
                                     % (where, part, e['tasks_arrived']))
    HEUR = {'random', 'first_fit', 'first_fit_decreasing', 'best_fit',
            'worst_fit', 'greedy_latency', 'round_robin'}
    identical = []
    for (tag, seed), arms in digests.items():
        names = sorted(n for n in arms if n not in HEUR)
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                x, y = names[i], names[j]
                if arms[x] == arms[y] and (x, y) not in allowed:
                    identical.append('%s seed=%s: %s and %s are byte-identical'
                                     % (tag, seed, x, y))
    fails += identical
    report = dict(run_dir=a.run_dir, episodes_checked=n_ep, failures=fails[:500],
                  n_failures=len(fails), weights=w)
    with open(os.path.join(a.run_dir, 'invariants_report.json'), 'w') as f:
        json.dump(report, f, indent=1)
    if fails:
        print('[FAIL] %d problem(s) in %d episodes; first ones:' % (len(fails), n_ep))
        for x in fails[:15]:
            print('   ', x)
        return 1
    print('[OK] %d episodes: reward closes from logged terms, every migration and '
          'violation charged, arrivals partition exactly, no identical arms' % n_ep)
    return 0


if __name__ == '__main__':
    sys.exit(main())
