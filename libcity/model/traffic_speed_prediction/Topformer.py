"""Topology-only forecasting backbone."""

from logging import getLogger

from libcity.model.traffic_speed_prediction.GPASTAEformer import GPASTAEformer


class Topformer(GPASTAEformer):
    def __init__(self, config, data_feature):
        # LibCity's ConfigParser iterates over key strings but does not expose
        # Mapping.keys(), so dict(config) treats each key as a key/value pair.
        topformer_config = dict(config.config) if hasattr(config, "config") else dict(config)
        requested_mode = topformer_config.get("expert_mode", "topo_only")
        if requested_mode != "topo_only":
            raise ValueError(
                "Topformer requires expert_mode='topo_only', got {!r}".format(
                    requested_mode
                )
            )
        topformer_config["expert_mode"] = "topo_only"
        super().__init__(topformer_config, data_feature)
        getLogger().info(
            "[Topformer] canonical alias of GPASTAEformer(expert_mode=topo_only)"
        )
