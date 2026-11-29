import torch
import torch.nn as nn
import json
import math
import os

print("=== NEX 3.0 v3 ===")

# --- 1. CARREGAR ---
texto_final = ""
conversas_antigas = []
caminho_json = "treino2.json"

if os.path.exists("treino.txt"):
    with open("treino.txt", "r", encoding="utf-8") as f:
        texto_final += f.read() + "\n"
    print("treino.txt carregado!")

if os.path.exists("treino2.json"):
    with open("treino2.json", "r", encoding="utf-8") as f:
        try:
            conversas_antigas = json.load(f)
        except:
            conversas_antigas = []
    print(f"treino2.json carregado! {len(conversas_antigas)} conversas")
    for c in conversas_antigas:
        p = c.get("pergunta", "")
        r = c.get("resposta", "")
        texto_final += f"\nPERGUNTA: {p}\nRESPOSTA: {r}\n"

if len(texto_final) == 0:
    texto_final = "PERGUNTA: oi\nRESPOSTA: Olá! Eu sou o NEX 3.0\n"

# --- 2. MEMÓRIA ---
def procurar_memoria(pergunta):
    pergunta = pergunta.lower().strip()
    melhor = None
    melhor_score = 0
    for c in conversas_antigas:
        p = c.get("pergunta", "").lower().strip()
        if p == pergunta:
            return c.get("resposta", "")
        palavras = set(pergunta.split()) & set(p.split())
        if len(palavras) > melhor_score:
            melhor_score = len(palavras)
            melhor = c.get("resposta", "")
    if melhor and melhor_score >= 1:
        return melhor
    return None

# --- 3. TRANSFORMER ---
chars = sorted(list(set(texto_final)))
vocab_size = len(chars)
char_to_idx = {ch: i for i, ch in enumerate(chars)}
idx_to_char = {i: ch for i, ch in enumerate(chars)}
def encode(s): return [char_to_idx[c] for c in s if c in char_to_idx]
def decode(l): return ''.join([idx_to_char[i] for i in l])
data = torch.tensor(encode(texto_final), dtype=torch.long)

class Block(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim*4), nn.GELU(), nn.Linear(dim*4, dim))
        self.dim = dim
    def forward(self, x):
        Q, K, V = self.q(x), self.k(x), self.v(x)
        scores = Q @ K.transpose(-2, -1) / math.sqrt(self.dim)
        mask = torch.tril(torch.ones_like(scores)).bool()
        scores = scores.masked_fill(~mask, -1e9)
        attn = torch.softmax(scores, dim=-1) @ V
        x = x + attn
        x = x + self.mlp(self.norm2(x))
        return x

class NEX3(nn.Module):
    def __init__(self):
        super().__init__()
        dim = 128
        self.emb = nn.Embedding(vocab_size, dim)
        self.pos = nn.Embedding(64, dim)
        self.blocks = nn.Sequential(*[Block(dim) for _ in range(3)])
        self.final = nn.Linear(dim, vocab_size)
    def forward(self, x):
        pos = torch.arange(x.shape[1])
        x = self.emb(x) + self.pos(pos)
        x = self.blocks(x)
        return self.final(x)

model = NEX3()
opt = torch.optim.Adam(model.parameters(), lr=0.001)

# --- 4. TREINO CORRIGIDO ---
print("Treinando NEX 3.0...")
for epoca in range(500):
    if len(data) < 33: break
    start = torch.randint(0, len(data)-33, (1,)).item()
    chunk = data[start:start+32].unsqueeze(0)
    entrada, alvo = chunk[:, :-1], chunk[:, 1:]
    logits = model(entrada)
    loss = nn.CrossEntropyLoss()(logits.view(-1, vocab_size), alvo.view(-1))
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    if epoca % 100 == 0:
        print(f"Época {epoca} - Loss: {loss.item():.4f}")
print("Treino pronto!")

def gerar(pergunta):
    model.eval()
    prompt = f"PERGUNTA: {pergunta}\nRESPOSTA:"
    contexto = torch.tensor([encode(prompt)], dtype=torch.long)
    with torch.no_grad():
        for _ in range(40):
            out = model(contexto[:, -32:])
            probs = torch.softmax(out[:, -1] / 0.7, dim=-1)
            prox = torch.multinomial(probs, 1)
            contexto = torch.cat([contexto, prox], dim=1)
            texto = decode(contexto[0].tolist())
            if "\nPERGUNTA:" in texto[len(prompt):] or texto.count("\n") > 2:
                break
    texto_completo = decode(contexto[0].tolist())
    resp = texto_completo[len(prompt):].split("PERGUNTA:")[0].strip().split("\n")[0]
    return resp if resp else "Hmm, ainda estou aprendendo sobre isso."

# --- 5. CHAT ---
novas = []
print("\nNEX 3.0 pronto! Digite 'sair' para salvar.")
while True:
    pergunta = input("\nVocê: ")
    if pergunta.lower().strip() == "sair":
        break
    
    resposta_mem = procurar_memoria(pergunta)
    if resposta_mem:
        resposta = resposta_mem
    else:
        resposta = gerar(pergunta)
    
    print(f"NEX 3.0: {resposta}")
    novas.append({"pergunta": pergunta, "resposta": resposta})

if novas:
    todas = conversas_antigas + novas
    with open(caminho_json, "w", encoding="utf-8") as f:
        json.dump(todas, f, ensure_ascii=False, indent=2)
    print(f"\nSalvo! Total agora: {len(todas)}")
print("NEX 3.0 encerrado!")
