.PHONY: install test lint demo fix smoke
install: ; pip install -e ".[dev,llm]"
test:    ; pytest -q
lint:    ; ruff check .
demo:    ; python scripts/demo.py                                        # offline, no key
smoke:   ; python scripts/smoke_llm.py                                   # real model, needs .env
fix:     ; python -m agent "Fix the failing test" --repo examples/buggy_shop   # edits the example in place; undo with: python -m agent rewind --repo examples/buggy_shop
