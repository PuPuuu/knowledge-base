SHELL := /bin/bash
HUGO ?= $(if $(wildcard site/bin/hugo),site/bin/hugo,hugo)
OINK := b2a387111d2bf8b5f3a4d42c37cad6adf827d335

.PHONY: build serve theme
build: theme
	@mkdir -p .hugo_cache
	@set -o pipefail; NO_COLOR=1 "$(HUGO)" --environment production --minify --printPathWarnings 2>&1 | tee .hugo_cache/build.log
	@if grep -Eq '^(WARN|ERROR)' .hugo_cache/build.log; then exit 1; fi
	@test -s public/llms.txt && test -s public/index.html && compgen -G 'public/offline-search-index*.json' >/dev/null
	@set -e; for note in deep-learning/[0-9]*.md; do \
	  id=$${note##*/}; id=$${id%%-*}; \
	  test -s public/deep-learning/$$id/index.html; \
	  test -s public/deep-learning/$$id/index.md; \
	  grep -Fq "/deep-learning/$$id/index.md" public/llms.txt; \
	done

serve: theme
	"$(HUGO)" server --bind 127.0.0.1 --baseURL http://127.0.0.1:1313/ --disableFastRender --renderToMemory

theme:
	@test -d site/themes/oink/.git || git clone --depth 1 --branch v1.9.2 https://github.com/pgsty/oink.git site/themes/oink
	@test "$$(git -C site/themes/oink rev-parse HEAD)" = "$(OINK)" || { echo 'OINK checkout does not match v1.9.2'; exit 1; }
