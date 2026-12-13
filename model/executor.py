"""Training diagnostics for the forecasting executor."""
import json
import os
import torch
from libcity.executor.flow_expert_gate_executor import FlowExpertGateExecutor


class DiagnosticContract:
    def _write_optimizer_contract(self):
        if not getattr(self.model, 'memory_removed', False):
            return super()._write_optimizer_contract()
        optimizer_ids = {id(p) for g in self.optimizer.param_groups for p in g['params']}
        named = dict(self.model.named_parameters())
        trainable = [n for n, p in named.items() if p.requires_grad]
        adapter = [n for n in named if n == 'memory_gate' or n.startswith('memory_projection.')]
        checks = {
            'all_trainable_parameters_in_optimizer': all(id(named[n]) in optimizer_ids for n in trainable),
            'no_frozen_parameters_in_optimizer': all(id(p) not in optimizer_ids
                                                     for n, p in named.items() if not p.requires_grad),
            'memory_encoders_frozen': all(not p.requires_grad for n, p in named.items()
                                          if n.startswith(('temporal_memory.', 'spatial_memory.'))),
            'memory_adapter_frozen_and_excluded': bool(adapter) and all(
                not named[n].requires_grad and id(named[n]) not in optimizer_ids for n in adapter),
            'memory_readouts_removed': (getattr(self.model, 'temporal_readout', None) is None
                                        and getattr(self.model, 'spatial_readout', None) is None),
        }
        contract = {'schema': 'd_functional_group_v2_memory_removed_optimizer_contract',
                    'status': 'pass' if all(checks.values()) else 'fail', 'checks': checks,
                    'variant': self.model.d_variant,
                    'cdr_zero_gate_safe_weight_decay': bool(
                        self.config.get('cdr_zero_gate_safe_weight_decay', False)),
                    'trainable_parameter_count': len(trainable),
                    'frozen_adapter_parameters': adapter}
        with open(os.path.join(self.evaluate_res_dir, 'optimizer_contract.json'), 'w') as f:
            json.dump(contract, f, indent=2, sort_keys=True)
        if contract['status'] != 'pass':
            raise RuntimeError('Memory-removed optimizer contract failed: ' + repr(checks))
        return contract

    def _write_training_contract(self, dataloader):
        diagnostics = self._memory_diagnostics(dataloader, epoch_idx=None,
                                               split='validation_best_checkpoint')
        checks = {
            'encoders_frozen': all(not p.requires_grad for n, p in self.model.named_parameters()
                                   if n.startswith(('temporal_memory.', 'spatial_memory.'))),
            'parameters_finite': all(torch.isfinite(p).all().item() for p in self.model.parameters()),
        }
        report = {'schema': 'd_functional_group_training_contract_v1',
                  'status': 'pass' if all(checks.values()) else 'fail', 'checks': checks,
                  'diagnostics': diagnostics,
                  'activity_policy': 'report_only; branch/gate activity never blocks test'}
        for name in ('_memory_training_contract_path', '_cdr_training_contract_path'):
            path = getattr(self, name, None)
            if path:
                with open(path, 'w') as f:
                    json.dump(report, f, indent=2)
        if report['status'] != 'pass':
            raise RuntimeError('Frozen/finite contract failed: ' + repr(checks))
        return report


class ForecastExecutor(DiagnosticContract, FlowExpertGateExecutor):
    pass
