"""cBioPortal Datahub integration module. Runs offline: all HTTP calls are stubbed."""

from __future__ import annotations

import io
import urllib.error

import pytest

from src.services import cbioportal_fetcher as cf


class _FakeResponse(io.BytesIO):
    def __init__(self, payload: bytes):
        super().__init__(payload)
        self.headers = {"Content-Length": str(len(payload))}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


@pytest.mark.parametrize(
    "raw, expected",
    [("brca_metabric", "brca_metabric"), ("BRCA-Metabric", "brca_metabric"), ("  luad tcga ", "luad_tcga"), ("acc__2019!", "acc_2019")],
)
def test_dataset_names_are_normalised_to_datahub_identifiers(raw, expected):
    assert cf._normalize_dataset_name(raw) == expected


def test_download_url_resolves_git_lfs_content():
    url = cf._build_download_url("brca_metabric", "data_mutations.txt")
    assert url == "https://github.com/cBioPortal/datahub/blob/master/public/brca_metabric/data_mutations.txt?raw=true"


def test_empty_dataset_name_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        cf.fetch_dataset("  !!  ", tmp_path)


def test_fetch_downloads_the_three_required_files(tmp_path, monkeypatch):
    requested = []

    def fake_urlopen(request, timeout=60):
        requested.append(request.full_url)
        return _FakeResponse(b"col_a\tcol_b\n" + b"x\ty\n" * 200)

    monkeypatch.setattr(cf.urllib.request, "urlopen", fake_urlopen)
    result = cf.fetch_dataset("BRCA Metabric", tmp_path)

    assert result.dataset == "brca_metabric"
    assert sorted(result.files_downloaded) == sorted(cf.REQUIRED_FILES)
    assert len(requested) == 3
    for path in (result.mutations_file, result.clinical_sample_file, result.clinical_patient_file):
        assert path.exists() and path.parent == tmp_path / "brca_metabric"


def test_cached_files_are_not_downloaded_again(tmp_path, monkeypatch):
    target = tmp_path / "brca_metabric"
    target.mkdir()
    for name in cf.REQUIRED_FILES:
        (target / name).write_text("cached")

    def fail_urlopen(*args, **kwargs):
        raise AssertionError("network should not be used for cached files")

    monkeypatch.setattr(cf.urllib.request, "urlopen", fail_urlopen)
    result = cf.fetch_dataset("brca_metabric", tmp_path)
    assert result.files_downloaded == []
    assert sorted(result.files_already_present) == sorted(cf.REQUIRED_FILES)


def test_git_lfs_pointer_is_detected_and_removed(tmp_path, monkeypatch):
    pointer = b"version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 123\n"
    monkeypatch.setattr(cf.urllib.request, "urlopen", lambda *a, **k: _FakeResponse(pointer))
    with pytest.raises(RuntimeError, match="Git LFS"):
        cf.fetch_dataset("brca_metabric", tmp_path)
    assert not (tmp_path / "brca_metabric" / cf.REQUIRED_FILES[0]).exists()


def test_missing_dataset_raises_file_not_found(tmp_path, monkeypatch):
    def not_found(request, timeout=60):
        raise urllib.error.HTTPError(request.full_url, 404, "Not Found", hdrs=None, fp=None)

    monkeypatch.setattr(cf.urllib.request, "urlopen", not_found)
    with pytest.raises(FileNotFoundError):
        cf.fetch_dataset("does_not_exist", tmp_path)
