import torch
from torch.optim import AdamW
from transformers import BertTokenizer

from transformer_modules.config import ModelArgs
from transformer_modules.model import Transformer


def make_lm_batch(tokenizer, text, block_size, device):
    """
    语言模型训练数据：
    - 把 text 编码成 ids
    - 截断到 block_size+1
    - x = ids[:-1], y = ids[1:]
    """
    enc = tokenizer(text, return_tensors="pt", truncation=True, padding=False)
    ids = enc["input_ids"][0]  # [T]
    if ids.numel() < 4:
        raise ValueError("text 太短，token 太少，无法训练。")

    # 截断到 block_size+1（保证能做 shift）
    ids = ids[: block_size + 1]
    x = ids[:-1].unsqueeze(0).to(device)  # [1, T-1]
    y = ids[1:].unsqueeze(0).to(device)   # [1, T-1]
    return x, y


@torch.no_grad()
def generate_greedy(model, input_ids, max_new_tokens, device):
    model.eval()
    input_ids = input_ids.to(device)

    for _ in range(max_new_tokens):
        logits, _ = model.forward(input_ids)       # 你模型推理分支输出 [B,1,V]
        next_id = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
        input_ids = torch.cat([input_ids, next_id], dim=1)
    return input_ids


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 关键：block_size / max_seq_len 要一致，且别设得太大（先小一点更容易 overfit）
    block_size = 128

    # ModelArgs( n_embd, n_heads, dim, dropout, max_seq_len, vocab_size, block_size, n_layer )
    args = ModelArgs(100, 10, 100, 0.1, block_size, 1000, block_size, 2)

    tokenizer = BertTokenizer.from_pretrained("bert-base-chinese")
    args.vocab_size = tokenizer.vocab_size

    model = Transformer(args).to(device)
    model.train()

    # 用一段稍长一点的文本，overfit 会更明显
    train_text = (
        "我喜欢快乐地学习大模型。"
        "我想要成为一个专业的大模型工程师。"
        "2026年的愿望是科研实习工业实习。"
        "我都可以实现。"
    )

    optimizer = AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)

    # 训练步数：先少量跑通，观察 loss 明显下降
    steps = 300
    print_interval = 50

    for step in range(1, steps + 1):
        x, y = make_lm_batch(tokenizer, train_text, block_size, device)

        # 训练：targets 不为 None 会走你模型的 loss 分支
        logits, loss = model.forward(x, targets:=(y))  # 兼容某些编辑器；等价于 model.forward(x, y)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % print_interval == 0:
            print(f"step {step}/{steps} | loss = {loss.item():.4f}")

    # 训练完尝试生成
    prompt = "我喜欢"
    prompt_ids = tokenizer(prompt, return_tensors="pt", padding=False)["input_ids"].to(device)

    gen_ids = generate_greedy(model, prompt_ids, max_new_tokens=100, device=device)
    out = tokenizer.decode(gen_ids[0].tolist(), skip_special_tokens=True)
    print("\n=== generation ===")
    print(out)


if __name__ == "__main__":
    print("开始训练 demo")
    main()