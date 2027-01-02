.PHONY: fmt build test install doctor check

fmt:
	cargo fmt
	ruff format
	find hanzo-* -type f \( -name "*.metal" -o -name "*.c" -o -name "*.cu" -o -name "*.hpp" -o -name "*.h" -o -name "*.cpp" \) -exec clang-format -i {} +

# All builds and tests route through Hanzo Factory CI (`hanzo build --cloud` / `hanzo test --cloud`).
# Never run host release/test builds outside a Factory CI runner (`CI=true`).
build:
	@if [ -n "$$CI" ] || [ -n "$$GITHUB_ACTIONS" ]; then \
		./scripts/build.sh; \
	else \
		hanzo build --cloud; \
	fi

test:
	@if [ -n "$$CI" ] || [ -n "$$GITHUB_ACTIONS" ]; then \
		nice -n 19 cargo test --locked -p hanzo-engine --lib -- --test-threads=2; \
	else \
		hanzo test --cloud; \
	fi

install:
	@if [ -n "$$CI" ] || [ -n "$$GITHUB_ACTIONS" ]; then \
		./scripts/build.sh --install; \
	else \
		hanzo build --cloud; \
	fi

check:
	@if [ -n "$$CI" ] || [ -n "$$GITHUB_ACTIONS" ]; then \
		./scripts/build.sh --check; \
	else \
		hanzo test --cloud; \
	fi

doctor:
	@if [ -x target/release/hanzo-engine ]; then \
		./target/release/hanzo-engine doctor; \
	elif [ -x target/debug/hanzo-engine ]; then \
		./target/debug/hanzo-engine doctor; \
	else \
		cargo run -p hanzo-cli --bin hanzo-engine -- doctor; \
	fi
