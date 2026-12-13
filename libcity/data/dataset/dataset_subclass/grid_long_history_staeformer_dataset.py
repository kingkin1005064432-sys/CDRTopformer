"""Load LibCity grid observations."""

from __future__ import annotations

import os

from libcity.data.dataset import TrafficStateDataset
from libcity.data.dataset.dataset_subclass.long_history_staeformer_dataset import (
    LONG_HISTORY_SCHEMA,
    LongHistorySTAEformerDataset,
)
from libcity.data.dataset.dataset_subclass.staeformer_dataset import STAEformerDataset


GRID_LONG_HISTORY_SCHEMA = "grid_long_history_staeformer_dataset_v1"


class GridLongHistorySTAEformerDataset(LongHistorySTAEformerDataset):
    """Construct long histories for grid cells."""

    def __init__(self, config):
        if bool(config.get("load_external", False)):
            raise ValueError(
                "GridLongHistorySTAEformerDataset v1 requires "
                "load_external=false; external columns would invalidate the "
                "scalar TOD/DOW feature contract"
            )
        config["use_row_column"] = False
        config["grid_history_protocol"] = True
        super().__init__(config)
        # Use eight-neighbor connectivity when requested without a relation file.
        adjacency_mode = str(config.get("grid_adjacency_mode", "legacy_zero"))
        if adjacency_mode not in {"legacy_zero", "eight_neighbor"}:
            raise ValueError("unknown grid_adjacency_mode: {}".format(adjacency_mode))
        if adjacency_mode == "eight_neighbor" and not os.path.exists(
            self.data_path + self.rel_file + ".rel"
        ):
            expected = [
                (index // self.len_column, index % self.len_column)
                for index in range(self.num_nodes)
            ]
            actual = [tuple(self.geo_to_rc[geo_id]) for geo_id in self.geo_ids]
            if actual != expected or self.num_nodes != self.len_row * self.len_column:
                raise ValueError("8-neighbor grid adjacency requires complete row-major .geo order")
            TrafficStateDataset._load_grid_rel(self)
        expected_steps_per_day = int(config.get("steps_per_day", 0))
        if expected_steps_per_day <= 0:
            raise ValueError("grid adapter requires positive steps_per_day")
        expected_interval = 86400 // expected_steps_per_day
        if expected_interval != int(self.time_intervals):
            raise ValueError(
                "steps_per_day/time_intervals mismatch: expected {} seconds "
                "from steps_per_day={}, received {}".format(
                    expected_interval, expected_steps_per_day, self.time_intervals
                )
            )
        self.grid_history_schema = GRID_LONG_HISTORY_SCHEMA
        self.grid_data_format = "native .grid node-major -> [time,node,feature]"
        self.grid_geo_format = "native .geo row-major coordinates"
        self.cache_file_name = os.path.join(
            self.cache_file_folder,
            "grid_long_history_{}_{}.npz".format(
                LONG_HISTORY_SCHEMA, self.parameters_str
            ),
        )

    def _load_geo(self):
        # Load coordinates through the base dataset.
        TrafficStateDataset._load_grid_geo(self)

    def _load_rel(self):
        if os.path.exists(self.data_path + self.rel_file + ".rel"):
            TrafficStateDataset._load_rel(self)
        else:
            TrafficStateDataset._load_grid_rel(self)

    def _load_dyna(self, filename):
        values = TrafficStateDataset._load_grid_3d(self, filename)
        if values.ndim != 3 or values.shape[1] != self.num_nodes:
            raise ValueError(
                "grid loader returned {}, expected [time, {}, feature]".format(
                    tuple(values.shape), self.num_nodes
                )
            )
        if isinstance(self.data_col, (list, tuple)):
            expected_features = len(self.data_col)
        else:
            expected_features = 1 if self.data_col else values.shape[-1]
        if values.shape[-1] != expected_features:
            raise ValueError(
                "grid data_col resolved to {} feature(s), received {}".format(
                    expected_features, values.shape[-1]
                )
            )
        return values

    def _add_external_information(self, df, ext_data=None):
        if ext_data is not None:
            raise ValueError(
                "grid adapter v1 does not append external .ext features"
            )
        return STAEformerDataset._add_external_information_3d(self, df, None)

    def get_data_feature(self):
        feature = super().get_data_feature()
        feature.update(
            {
                "dataset_class": type(self).__name__,
                "grid_history_schema": self.grid_history_schema,
                "grid_data_format": self.grid_data_format,
                "grid_geo_format": self.grid_geo_format,
                "grid_layout": {
                    "len_row": int(self.len_row),
                    "len_column": int(self.len_column),
                    "num_nodes": int(self.num_nodes),
                },
                "len_row": int(self.len_row),
                "len_column": int(self.len_column),
                "use_row_column": False,
            }
        )
        return feature
