from scripts.run_c500_m1_profile_sweep import build_manifest


def test_profile_sweep_manifest_is_independent_and_complete(tmp_path):
    manifest = build_manifest(
        model="/models/qwen",
        batches=[1, 8],
        seqlens=[1024],
        nparts=[1, 16],
        output_dir=tmp_path,
        max_tokens=32,
        python_executable="python-test",
    )
    assert len(manifest) == 8
    assert {case["path"] for case in manifest} == {"v7", "m1"}
    assert all("--path" in case["command"] for case in manifest)
    assert all(case["command"][0] == "python-test" for case in manifest)


def test_profile_sweep_manifest_rejects_invalid_np(tmp_path):
    try:
        build_manifest(
            model="/models/qwen",
            batches=[1],
            seqlens=[1024],
            nparts=[3],
            output_dir=tmp_path,
            max_tokens=32,
        )
    except ValueError as exc:
        assert "powers of two" in str(exc)
    else:
        raise AssertionError("invalid NP was accepted")
