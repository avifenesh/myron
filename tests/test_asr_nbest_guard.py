"""Speech manifest checks must work with and without loading PCM."""

import hashlib

import numpy as np
import pytest

from myron.contracts import LeakageGuard
from myron.contracts.leak_guard import pcm16_md5

PCM = np.array([[0, 1], [-1, 300]], dtype=">i2")
DIGEST = hashlib.md5(bytes.fromhex("00000100ffff2c01")).hexdigest()
OTHER = hashlib.md5(b"\x01\x00").hexdigest()


@pytest.mark.parametrize("field", ["audio_md5", "pcm_md5"])
def test_pcm_only_manifest_hits_decoded_registration(field):
    guard = LeakageGuard()
    guard.register_held_out_audio(PCM)
    receipt = guard.audit_rows([{"split": "fit", field: DIGEST.upper()}])
    assert not receipt.passed and receipt.pcm_md5_hits == 1
    assert pcm16_md5(PCM) == DIGEST


@pytest.mark.parametrize("field", ["never_train", "held_out"])
def test_exclusions_cannot_be_merged_into_fit(field):
    guard = LeakageGuard()
    result = guard.audit_rows([{"split": "fit", field: True}])
    assert not result.passed and result.never_train_marker_found
    assert guard.audit_rows([{"split": "fit", field: False}]).passed


@pytest.mark.parametrize("roles", [("fit", "dev"), ("valid", "fit"), ("train", "dev")])
def test_manifest_split_aliases(roles):
    guard = LeakageGuard()
    result = guard.audit_rows([{"split": role, "group_id": "same"} for role in roles])
    assert not result.passed and result.train_val_group_overlap == 1
    audio = guard.audit_rows([{"role": role, "audio_md5": DIGEST} for role in roles])
    assert not audio.passed and audio.pcm_md5_hits == 1


def test_digest_registration_checks_decoded_audio_and_groups():
    guard = LeakageGuard()
    guard.register_held_out_audio_md5(DIGEST, "one")
    assert not guard.audit_rows([{"group_id": "one"}]).passed
    first = guard.audit_rows([{"audio": "a"}], None, {"a": PCM})
    assert not first.passed and first.pcm_md5_hits == 1
    assert guard.audit_rows([{"audio_id": "a", "pcm_md5": OTHER}]).passed
    assert guard.audit_rows([{"text": "text-only records still work"}]).passed
    missing = guard.audit_rows([{"audio_id": "unknown"}])
    assert not missing.passed and missing.invalid_audio_hashes == 1


@pytest.mark.parametrize("bad", [None, 123, "", "00" * 16, "cc" * 15, "G" * 32])
def test_corrupt_digests_and_missing_flac_checksum(bad):
    guard = LeakageGuard()
    with pytest.raises(ValueError):
        guard.register_held_out_audio_md5(bad)
    r = guard.audit_rows([{"audio_md5": bad}])
    assert not r.passed and r.invalid_audio_hashes == 1


def test_conflicting_audio_identities_fail_closed():
    guard = LeakageGuard()
    r = guard.audit_rows([{"audio_md5": OTHER, "pcm_md5": DIGEST}])
    assert not r.passed and r.invalid_audio_hashes == 1
    guard.register_held_out_audio_md5(DIGEST)
    conflict = guard.audit_rows([{"audio_id": 3, "audio_md5": OTHER}], audio_lookup={3: PCM})
    assert not conflict.passed and conflict.invalid_audio_hashes == 1 and conflict.pcm_md5_hits == 1
    row = {"audio_id": 3, "audio_md5": DIGEST, "pcm_md5": DIGEST.upper()}
    exact = guard.audit_rows([row], audio_lookup={3: PCM})
    assert not exact.passed and exact.pcm_md5_hits == 1 and exact.invalid_audio_hashes == 0
