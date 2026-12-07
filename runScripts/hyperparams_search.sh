export CUDA_VISIBLE_DEVICES=""
mkdir -p logs
for model in DisRNN DisLRU LSTM; do
  for lr in 5e-4 1e-3; do
    for gamma in 0.9 0.933 0.95; do
      echo "$model $lr $gamma"
    done
  done
done | xargs -P 9 -L 1 sh -c \
  'python3 -u main.py --train --training_eps 400000 --seed 42 --models $0 --lr $1 --gamma $2 \
                      --resume checkpoint_ep199999.pt \
      >> logs/seed42_$0_lr$1_gamma$2.txt 2>&1'