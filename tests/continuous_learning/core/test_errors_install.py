from continuous_learning.core.errors import message
from continuous_learning.core.errors_install import ExtraInstallFailed, ExtraUninstallFailed, component_names


def test_a_failed_install_or_removal_names_the_component_and_not_the_extra_id():
    assert component_names("ml, sam")["en"] == "PyTorch image models (timm), SAM 2.1"
    assert component_names("custom") == {"pt": "custom", "en": "custom"}
    failed = ExtraInstallFailed("seggpt", "pip exited with 1", "offline")
    assert "SegGPT" in message(failed.code, failed.public_params, "pt") and "extra" not in str(failed)
    removal = ExtraUninstallFailed("mobilesam")
    assert message(removal.code, removal.public_params).startswith("The removal of MobileSAM")
