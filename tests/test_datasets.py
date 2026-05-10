"""Tests for benchpress.datasets."""

from benchpress.datasets import (
    DatasetConfig,
    DATASET_CONFIGS,
    SHORT_CONTEXT_DATASETS,
    MID_RANGE_DATASETS,
    IN_DOMAIN_DATASETS,
    OUT_OF_DOMAIN_DATASETS,
    ALL_DATASETS,
)


class TestConstants:
    def test_short_context_count(self):
        assert len(SHORT_CONTEXT_DATASETS) == 6

    def test_mid_range_count(self):
        assert len(MID_RANGE_DATASETS) == 4

    def test_all_datasets_count(self):
        assert len(ALL_DATASETS) == 10

    def test_all_is_short_plus_mid(self):
        assert ALL_DATASETS == SHORT_CONTEXT_DATASETS + MID_RANGE_DATASETS

    def test_in_domain_subset_of_short(self):
        for ds in IN_DOMAIN_DATASETS:
            assert ds in SHORT_CONTEXT_DATASETS

    def test_out_of_domain_subset_of_short(self):
        for ds in OUT_OF_DOMAIN_DATASETS:
            assert ds in SHORT_CONTEXT_DATASETS

    def test_in_out_domain_cover_short(self):
        assert set(IN_DOMAIN_DATASETS) | set(OUT_OF_DOMAIN_DATASETS) == set(SHORT_CONTEXT_DATASETS)

    def test_no_overlap_in_out(self):
        assert set(IN_DOMAIN_DATASETS) & set(OUT_OF_DOMAIN_DATASETS) == set()


class TestDatasetConfigs:
    def test_all_datasets_have_config(self):
        for ds in ALL_DATASETS:
            assert ds in DATASET_CONFIGS, f"Missing config for {ds}"

    def test_config_fields(self):
        for name, config in DATASET_CONFIGS.items():
            assert isinstance(config, DatasetConfig)
            assert config.name == name
            assert config.subset in ("short", "mid_range")
            assert config.split in ("validation", "dev", "test")
            assert config.max_generation_tokens > 0
            assert config.template_type in ("extractive_qa", "qa", "inline")
            assert config.hf_source

    def test_short_configs_are_short(self):
        for ds in SHORT_CONTEXT_DATASETS:
            assert DATASET_CONFIGS[ds].subset == "short"

    def test_mid_range_configs_are_mid(self):
        for ds in MID_RANGE_DATASETS:
            assert DATASET_CONFIGS[ds].subset == "mid_range"

    def test_longbench_are_inline(self):
        for ds in MID_RANGE_DATASETS:
            assert DATASET_CONFIGS[ds].template_type == "inline"


class TestImports:
    def test_public_api_imports(self):
        import benchpress
        assert hasattr(benchpress, "load")
        assert hasattr(benchpress, "evaluate")
        assert hasattr(benchpress, "aggregate")
        assert hasattr(benchpress, "get_templates")
        assert hasattr(benchpress, "prepare_prompt")
        assert hasattr(benchpress, "normalize")
        assert hasattr(benchpress, "ALL_DATASETS")
        assert hasattr(benchpress, "DATASET_CONFIGS")
        assert hasattr(benchpress, "teacher_normalized_score")
