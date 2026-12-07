mkdir -p logs
for R in 2 3; do
  echo "$R"
done | xargs -P 2 -L 1 sh -c \
  'python3 -u main.py --train --training_eps 400000 --seed 42 --models DisLRU --R $0 \
      >> logs/seed42_DisLRU$0_lr1e-3_gamma0.9.txt 2>&1'