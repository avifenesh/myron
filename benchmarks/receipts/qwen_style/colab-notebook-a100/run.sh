#!/bin/bash
# Colab notebook from Myron main, end to end on one A100: q38, auto checkpoint (expects the public W8 pack), 512 tokens.
set -eu
W=$HOME/nb; mkdir -p $W/content $W/out; cd $W
git clone -q https://github.com/avifenesh/myron.git src && git -C src checkout -q e326261
uv venv -q --python 3.12 drv
cd src && uv pip install -q --python ../drv/bin/python datasets 2>/dev/null; ../drv/bin/python experiments/qwen_style/books.py $W/books > $W/out/books.log 2>&1 || true; cd ..
ls $W/books | tee $W/out/books-files.txt
sha256sum $W/books/*.jsonl | tee $W/out/books-sha256.txt
cp $W/books/train.jsonl $W/content/train.jsonl
cp $W/books/test.jsonl $W/content/valid.jsonl
drv/bin/python -u drive.py src/experiments/qwen_style/colab.ipynb $W/content > out/notebook.log 2>&1; echo "exit=$?" >> out/notebook.log
tail -20 out/notebook.log
find content -maxdepth 2 -name history.json -exec cp {} out/ \;
echo NB_DONE
