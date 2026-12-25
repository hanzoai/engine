"""Exercise build provenance scripts offline in minimal Cargo checkouts and source archives."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


REPO_ROOT = Path(__file__).resolve().parents[1]
BUILD_RS = REPO_ROOT / "hanzo-cli" / "build.rs"
ENGINE_BUILD_RS = REPO_ROOT / "hanzo-engine" / "build.rs"
TRAIN_BUILD_RS = REPO_ROOT / "hanzo-train" / "build.rs"


class Provenance(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.env = {k: v for k, v in os.environ.items()
                    if not k.startswith(("GIT_", "HANZO_ENGINE_", "CARGO_FEATURE_"))
                    and k not in ("GITHUB_SHA", "CI_COMMIT_SHA")}
        self.env.update(CARGO_TARGET_DIR=str(self.root / "target"),
                        GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull)
        self.repo = self.root / "work"
        self.repo.mkdir()
        self.cmd("git", "init", "-q")
        subdir = self.repo / "cli"
        subdir.mkdir()
        shutil.copy(BUILD_RS, subdir)
        (subdir / "Cargo.toml").write_text(
            '[package]\nname="provenance"\nversion="1.0.0"\nedition="2021"\n'
            '[[bin]]\nname="provenance"\npath="main.rs"\n')
        (subdir / "main.rs").write_text(
            'fn main() { println!("{} {}", env!("HANZO_ENGINE_VERSION"), '
            'env!("HANZO_ENGINE_COMMIT")); }\n')
        self.cmd("git", "add", "cli")
        self.commit()

    def cmd(self, *args, cwd=None, extra_env=None):
        env = dict(self.env)
        if extra_env:
            for k, v in extra_env.items():
                if v is None:
                    env.pop(k, None)
                else:
                    env[k] = v
        return subprocess.check_output(
            args, cwd=cwd or self.repo, text=True, env=env
        ).strip()

    def commit(self):
        self.cmd("git", "-c", "user.name=Test", "-c", "user.email=local@example.invalid",
                 "commit", "-q", "--allow-empty", "-m", "advance")

    def version(self, expected="1.0.0", extra_env=None):
        self.assertEqual(self.cmd("cargo", "run", "--offline", "--quiet", "--manifest-path",
                                  "cli/Cargo.toml", extra_env=extra_env),
                         expected + " " + self.cmd("git", "rev-parse", "--short=12", "HEAD"))

    def test_advance_without_touching_sources(self):
        self.version()
        self.commit()
        self.version()

    def test_linked_worktree(self):
        sibling = self.root / "linked"
        self.cmd("git", "worktree", "add", "-q", "-b", "test/linked", str(sibling))
        self.repo = sibling
        self.version()
        self.commit()
        self.version()
        self.cmd("git", "tag", "v1.2.0")
        self.version("1.2.0")
        self.cmd("git", "pack-refs", "--all")
        self.version("1.2.0")
        self.commit()
        self.version("1.2.0")
        self.cmd("git", "checkout", "-q", "--detach", "HEAD~1")
        self.version("1.2.0")

    def test_checkout_precedence_with_ci_env(self):
        ci_sha = "1" * 40
        gh_sha = "2" * 40
        explicit = "e23afe0351234567890abcdef0123456789abcde"
        # In a git checkout, HEAD wins over CI fallbacks.
        self.version(extra_env={"GITHUB_SHA": gh_sha, "CI_COMMIT_SHA": ci_sha})
        # Explicit HANZO_ENGINE_COMMIT retains precedence in hanzo-cli/build.rs.
        self.assertEqual(
            self.cmd("cargo", "run", "--offline", "--quiet", "--manifest-path", "cli/Cargo.toml",
                     extra_env={"HANZO_ENGINE_COMMIT": explicit, "GITHUB_SHA": gh_sha}),
            f"1.0.0 {explicit[:12]}",
        )

    def test_source_archive_cli_commit_fallbacks(self):
        archive = self.root / "archive-cli"
        archive.mkdir()
        shutil.copy(BUILD_RS, archive / "build.rs")
        (archive / "Cargo.toml").write_text(
            '[package]\nname="archive-cli"\nversion="1.0.0"\nedition="2021"\n'
            '[[bin]]\nname="archive-cli"\npath="main.rs"\n')
        (archive / "main.rs").write_text(
            'fn main() { println!("{} {}", env!("HANZO_ENGINE_VERSION"), '
            'env!("HANZO_ENGINE_COMMIT")); }\n')

        run = lambda extra: self.cmd(
            "cargo", "run", "--offline", "--quiet", "--manifest-path", "Cargo.toml",
            cwd=archive,
            extra_env={"GIT_CEILING_DIRECTORIES": str(self.root), **extra},
        )
        ci_sha = "a" * 40
        gh_sha = "b" * 40
        explicit_full = "c" * 40

        self.assertEqual(run({}), "1.0.0 unknown")
        self.assertEqual(run({"CI_COMMIT_SHA": ci_sha}), f"1.0.0 {ci_sha[:12]}")
        self.assertEqual(
            run({"CI_COMMIT_SHA": ci_sha, "GITHUB_SHA": gh_sha}),
            f"1.0.0 {gh_sha[:12]}",
        )
        self.assertEqual(
            run({"CI_COMMIT_SHA": ci_sha, "GITHUB_SHA": gh_sha,
                 "HANZO_ENGINE_COMMIT": explicit_full}),
            f"1.0.0 {explicit_full[:12]}",
        )
        self.assertEqual(
            run({"HANZO_ENGINE_COMMIT": "e23afe035"}),
            "1.0.0 e23afe035",
        )

    def test_engine_build_rs_source_archive_and_checkout_precedence(self):
        archive = self.root / "archive-engine"
        (archive / "src").mkdir(parents=True)
        shutil.copy(ENGINE_BUILD_RS, archive / "build.rs")
        (archive / "Cargo.toml").write_text(
            '[package]\nname="archive-engine"\nversion="1.0.0"\nedition="2021"\n'
            '[features]\ncuda = []\ncudnn = []\nrocm = []\n'
            '[[bin]]\nname="archive-engine"\npath="src/main.rs"\n')
        (archive / "src" / "main.rs").write_text(
            'fn main() { println!("{} {} {}", env!("GIT_REVISION"), '
            'env!("HANZO_ENGINE_BUILD_GIT_SHA"), env!("HANZO_ENGINE_BUILD_GIT_SOURCE")); }\n')

        run = lambda extra: self.cmd(
            "cargo", "run", "--offline", "--quiet", "--manifest-path", "Cargo.toml",
            cwd=archive,
            extra_env={"GIT_CEILING_DIRECTORIES": str(self.root), **extra},
        )
        ci_sha = "1" * 40
        gh_sha = "2" * 40
        explicit = "3" * 40

        self.assertEqual(run({}), "unknown unknown unknown")
        self.assertEqual(run({"CI_COMMIT_SHA": ci_sha}), f"{ci_sha} {ci_sha} declared")
        self.assertEqual(
            run({"CI_COMMIT_SHA": ci_sha, "GITHUB_SHA": gh_sha}),
            f"{gh_sha} {gh_sha} declared",
        )
        self.assertEqual(
            run({"CI_COMMIT_SHA": ci_sha, "GITHUB_SHA": gh_sha,
                 "HANZO_ENGINE_COMMIT": explicit}),
            f"{explicit} {explicit} declared",
        )

        # In a git checkout, git HEAD takes precedence over declared env vars.
        checkout = self.root / "checkout-engine"
        shutil.copytree(archive, checkout)
        (checkout / "Cargo.toml").write_text(
            (checkout / "Cargo.toml").read_text().replace("archive-engine", "checkout-engine")
        )
        self.cmd("git", "init", "-q", cwd=checkout)
        self.cmd("git", "add", ".", cwd=checkout)
        self.cmd("git", "-c", "user.name=Test", "-c", "user.email=local@example.invalid",
                 "commit", "-q", "-m", "init", cwd=checkout)
        head = self.cmd("git", "rev-parse", "HEAD", cwd=checkout)
        self.assertEqual(
            self.cmd(
                "cargo", "run", "--offline", "--quiet", "--manifest-path", "Cargo.toml",
                cwd=checkout,
                extra_env={"GIT_CEILING_DIRECTORIES": str(self.root),
                           "CI_COMMIT_SHA": ci_sha, "GITHUB_SHA": gh_sha,
                           "HANZO_ENGINE_COMMIT": explicit},
            ),
            f"{head} {head} checkout",
        )

    def test_train_build_rs_source_archive_and_checkout_precedence(self):
        archive = self.root / "archive-train"
        archive.mkdir()
        shutil.copy(TRAIN_BUILD_RS, archive / "build.rs")
        (archive / "Cargo.toml").write_text(
            '[package]\nname="archive-train"\nversion="1.0.0"\nedition="2021"\n'
            '[[bin]]\nname="archive-train"\npath="main.rs"\n')
        (archive / "main.rs").write_text(
            'fn main() { println!("{}", env!("HANZO_ENGINE_BUILD_GIT_SHA")); }\n')

        run = lambda extra: self.cmd(
            "cargo", "run", "--offline", "--quiet", "--manifest-path", "Cargo.toml",
            cwd=archive,
            extra_env={"GIT_CEILING_DIRECTORIES": str(self.root), **extra},
        )
        ci_sha = "4" * 40
        gh_sha = "5" * 40
        explicit = "6" * 40

        self.assertEqual(run({}), "unknown")
        self.assertEqual(run({"CI_COMMIT_SHA": ci_sha}), ci_sha)
        self.assertEqual(run({"CI_COMMIT_SHA": ci_sha, "GITHUB_SHA": gh_sha}), gh_sha)
        self.assertEqual(
            run({"CI_COMMIT_SHA": ci_sha, "GITHUB_SHA": gh_sha,
                 "HANZO_ENGINE_COMMIT": explicit}),
            explicit,
        )

        checkout = self.root / "checkout-train"
        shutil.copytree(archive, checkout)
        (checkout / "Cargo.toml").write_text(
            (checkout / "Cargo.toml").read_text().replace("archive-train", "checkout-train")
        )
        self.cmd("git", "init", "-q", cwd=checkout)
        self.cmd("git", "add", ".", cwd=checkout)
        self.cmd("git", "-c", "user.name=Test", "-c", "user.email=local@example.invalid",
                 "commit", "-q", "-m", "init", cwd=checkout)
        head = self.cmd("git", "rev-parse", "HEAD", cwd=checkout)
        self.assertEqual(
            self.cmd(
                "cargo", "run", "--offline", "--quiet", "--manifest-path", "Cargo.toml",
                cwd=checkout,
                extra_env={"GIT_CEILING_DIRECTORIES": str(self.root),
                           "CI_COMMIT_SHA": ci_sha, "GITHUB_SHA": gh_sha,
                           "HANZO_ENGINE_COMMIT": explicit},
            ),
            head,
        )


if __name__ == "__main__":
    unittest.main()
