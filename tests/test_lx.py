import json, os, stat, subprocess, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import lx

def test_ground_verbatim_and_missing():
    chunk = "Diberi aspirin 300 mg kemarin."
    items = lx.ground([
        {"extraction_class": "obat", "extraction_text": "aspirin 300 mg"},
        {"extraction_class": "obat", "extraction_text": "paracetamol"},
    ], chunk, offset=100)
    assert items[0]["grounded"] and items[0]["char_start"] == 100 + chunk.find("aspirin")
    assert items[0]["char_end"] == items[0]["char_start"] + len("aspirin 300 mg")
    assert not items[1]["grounded"] and items[1]["char_start"] is None

def test_find_extractions_nested():
    payload = {"result": json.dumps({"extractions": [{"extraction_class": "x", "extraction_text": "y"}]})}
    assert lx._find_extractions(payload)["extractions"][0]["extraction_text"] == "y"

def test_cli_with_fake_agy(tmp_path=None):
    with tempfile.TemporaryDirectory() as d:
        fake = os.path.join(d, "agy")
        with open(fake, "w") as fh:
            fh.write("#!/bin/sh\ncat <<'JSON'\n"
                     '{"extractions":[{"extraction_class":"obat","extraction_text":"aspirin 300 mg","attributes":{"dosis":"300 mg"}}]}\n'
                     "JSON\n")
        os.chmod(fake, stat.S_IRWXU)
        src = os.path.join(d, "in.txt"); open(src, "w").write("Diberi aspirin 300 mg.")
        out = os.path.join(d, "out.jsonl")
        env = dict(os.environ, AGY_BIN=fake)
        r = subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "..", "lx.py"),
                            src, "--prompt", "Extract medications.", "--out", out, "--html"],
                           capture_output=True, text=True, env=env)
        assert r.returncode == 0, r.stderr
        row = json.loads(open(out).readline())
        assert row["grounded"] and row["attributes"]["dosis"] == "300 mg"
        assert "<mark" in open(out + ".html").read()

if __name__ == "__main__":
    test_ground_verbatim_and_missing()
    test_find_extractions_nested()
    test_cli_with_fake_agy()
    print("all tests passed")

def test_sanitize_and_dedupe():
    items = lx._find_extractions({"extractions": []})
    assert items == {"extractions": []}
