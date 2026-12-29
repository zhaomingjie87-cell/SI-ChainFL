"""GuardBudgetSIChainFL = Phase2SIChainFL (unchanged) with the guard rows taken from a declared source.

Only _p2_build_splits is overridden. It first builds the identical Phase 2A partition (D_guard extra rows, D_dev, audit)
for every variant, so D_dev is the same across variants; then, for guard_source 'contrib' / 'root', it rebinds the
'guard' split that the unchanged Phase 2 _trust_transform evaluates. Nothing else (candidates, guard rule, step, norm
bound, committee, broadcast, logging) changes. The extra rows stay in the audit as 'guard_extra'.
"""
import numpy as np
import torch

import rare_event_data as red
from cross_dataset_phase2 import splits as SP
from cross_dataset_phase2.method import Phase2SIChainFL
from guard_budget import sources as S


class GuardBudgetSIChainFL(Phase2SIChainFL):
    def _p2_build_splits(self):
        super()._p2_build_splits()
        src = self.p2['guard_source']
        d, audit = self.d, self.p2_split_audit
        audit['guard_extra'] = dict(audit['guard'])
        vc, vt = (np.asarray(x.cpu() if hasattr(x, 'cpu') else x) for x in d.S['val'])
        c, t, info = S.guard_rows(src, vc, vt, self.root, d.S['guard'])
        if src != 'extra':
            labels = d.surge.detach().cpu().numpy() > 0.5
            horizon = int(getattr(self.cfg, 'event_horizon', 1) or 1)
            cls = red.classify_forecasting_events(labels, (c, t), d.w, horizon)
            d.S['guard'] = (c, t)
            d.n['guard'] = int(len(c))
            self._p2_cont['guard'] = torch.as_tensor(np.asarray(cls['continuation'], dtype=bool), device=self.dev)
            audit['guard'] = dict(SP.describe(f'guard ({src})', c, t, labels[t, c], cls['continuation']), **info)
        else:
            audit['guard'] = dict(audit['guard'], **info)
        dc, dt = d.S['dev']
        audit['guard_source'] = src
        audit['guard_dev_sample_overlap'] = SP.overlaps({'guard': (c, t), 'dev': (dc, dt)})['dev&guard']
        if audit['guard_dev_sample_overlap']:
            raise RuntimeError(f'guard ({src}) overlaps D_dev: {audit["guard_dev_sample_overlap"]} samples')
