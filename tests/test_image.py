from qwen36_repro.image import ensure_image
from qwen36_repro.lockfile import ImageSpec


def test_ensure_image_verifies_before_pull() -> None:
    commands: list[list[str]] = []
    image = ImageSpec(
        "ghcr.io/acme/qwen36@sha256:" + "a" * 64,
        "identity",
        "issuer",
    )

    def runner(command: list[str]) -> str:
        commands.append(command)
        if command[0] == "cosign":
            return "verified"
        if command[:3] == ["docker", "image", "inspect"]:
            return f'["{image.ref}"]'
        return image.ref

    ensure_image(image, runner=runner)
    assert commands[0][:2] == ["cosign", "verify"]
    assert commands[1] == ["docker", "pull", image.ref]
    assert commands[2][:3] == ["docker", "image", "inspect"]


def test_ensure_image_rejects_unexpected_local_digest() -> None:
    image = ImageSpec(
        "ghcr.io/acme/qwen36@sha256:" + "a" * 64,
        "identity",
        "issuer",
    )

    def runner(command: list[str]) -> str:
        if command[:3] == ["docker", "image", "inspect"]:
            return '["ghcr.io/acme/qwen36@sha256:' + "b" * 64 + '"]'
        return "verified"

    try:
        ensure_image(image, runner=runner)
    except RuntimeError as error:
        assert "expected digest" in str(error)
    else:
        raise AssertionError("unexpected digest was accepted")
