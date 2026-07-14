from qwen36_repro.report import redact, redact_tree


def test_redact_removes_tokens_ips_and_home_paths() -> None:
    fake_token = "hf" + "_abcdefghijklmnopqrstuvwxyz"
    private_ip = "192" + ".168.1.2"
    private_home = "/" + "home/alice/models"
    value = (
        f"token={fake_token} "
        f"{private_ip} {private_home}"
    )
    cleaned = redact(value)
    assert fake_token not in cleaned
    assert private_ip not in cleaned
    assert private_home not in cleaned


def test_redact_tree_cleans_nested_values() -> None:
    fake_token = "github" + "_pat_abcdefghijklmnopqrstuvwxyz"
    private_home = "/" + "Users/alice/run"
    cleaned = redact_tree(
        {"logs": [fake_token, private_home]}
    )
    assert cleaned == {
        "logs": ["[REDACTED_TOKEN]", "[REDACTED_HOME]/run"]
    }


def test_redact_preserves_numeric_firmware_but_cleans_sentence_ip() -> None:
    firmware = "96.10.00.00.01"
    private_ip = "192" + ".168.120.98"

    cleaned = redact(f"firmware={firmware}; server={private_ip}.")

    assert firmware in cleaned
    assert private_ip not in cleaned
    assert cleaned.endswith("[REDACTED_IP].")


def test_redact_tree_cleans_host_report_issue_tuples() -> None:
    private_ip = "192" + ".168.1.2"
    private_home = "/" + "home/alice/process"

    cleaned = redact_tree(
        {"issues": (f"active process {private_ip} {private_home}",)}
    )

    assert cleaned == {
        "issues": ["active process [REDACTED_IP] [REDACTED_HOME]/process"]
    }
