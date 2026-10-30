from mxflashattn.mma_metadata import infer_mma_metadata


def test_default_and_base_builds_share_nwarp_2_compatibility():
    assert infer_mma_metadata("mxmmadec.so") == {
        "mma_so": "mxmmadec.so",
        "mma_nwarp": "2",
        "mma_variant": "nwarp2",
    }
    assert infer_mma_metadata("/tmp/mxmmadec_base.so") == {
        "mma_so": "mxmmadec_base.so",
        "mma_nwarp": "2",
        "mma_variant": "nwarp2",
    }


def test_research_suffix_keeps_warp_count_for_runtime_guard():
    assert infer_mma_metadata("mxmmadec_w4s_cb.so") == {
        "mma_so": "mxmmadec_w4s_cb.so",
        "mma_nwarp": "4",
        "mma_variant": "nwarp4",
    }
    assert infer_mma_metadata("mxmmadec_w4sbwbnh.so") == {
        "mma_so": "mxmmadec_w4sbwbnh.so",
        "mma_nwarp": "4",
        "mma_variant": "nwarp4",
    }


def test_explicit_metadata_wins_over_filename_inference():
    assert infer_mma_metadata(
        "mxmmadec_experimental.so",
        nwarp="3",
        variant="nwarp3-fragment-v2",
    ) == {
        "mma_so": "mxmmadec_experimental.so",
        "mma_nwarp": "3",
        "mma_variant": "nwarp3-fragment-v2",
    }
