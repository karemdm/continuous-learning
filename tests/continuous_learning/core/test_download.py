"""The streamed download: which redirects it follows."""

from continuous_learning.core.download import allowed_redirect


def test_a_redirect_must_stay_on_https_and_on_an_allowed_host():
    start = "https://huggingface.co/org/net/resolve/x/model.bin"
    assert allowed_redirect(start, "https://us.aws.cdn.hf.co/xet-bridge-us/abc")
    assert allowed_redirect(start, "https://release-assets.githubusercontent.com/file")
    assert allowed_redirect(start, "https://huggingface.co/other")
    torchvision = "https://download.pytorch.org/models/maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth"
    assert allowed_redirect(torchvision, "https://download-r2.pytorch.org/models/maskrcnn.pth")
    assert not allowed_redirect(start, "http://cdn-lfs.hf.co/abc")  # away from https
    assert not allowed_redirect(start, "https://evil.example/model.bin")
    assert not allowed_redirect(start, "https://hf.co.evil.example/model.bin")
    assert allowed_redirect("http://127.0.0.1:9/a", "http://127.0.0.1:9/b")  # the origin of a local server
