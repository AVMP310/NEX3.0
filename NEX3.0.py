import torch
import torch.nn as nn
import json
import math
import os
import random
import re

print("=== NEX 3.0 v3 - FINAL ===")

# --- FUNÇÃO PARA LIMPAR CARACTERE QUEBRADO ---
# Isso corrige o erro '\udcc3' que travava na hora de salvar
def limpar(texto):
    if not isinstance(texto, str):
        texto = str(texto)
    return texto.encode('utf-8', errors='ignore').decode('utf-8', errors='ignore')

# --- 1. CARREGAR ---
texto_final = ""
conversas_antigas = []
caminho_json = "treino2.json"

if os.path.exists("treino.txt"):
    with open("treino.txt", "r", encoding="utf-8", errors="ignore") as f:
        texto_final += limpar(f.read()) + "\n"
    print("treino.txt carregado!")

if os.path.exists("treino2.json"):
    with open("treino2.json", "r", encoding="utf-8", errors="ignore") as f:
        try:
            conversas_antigas = json.load(f)
        except:
            conversas_antigas = []
    # Limpa as conversas antigas que já estavam quebradas
    conversas_antigas = [{"pergunta": limpar(c.get("pergunta", "")), "resposta": limpar(c.get("resposta", ""))} for c in conversas_antigas]
    print(f"treino2.json carregado! {len(conversas_antigas)} conversas")
    for c in conversas_antigas:
        p = c.get("pergunta", "")
        r = c.get("resposta", "")
        texto_final += f"\nPERGUNTA: {p}\nRESPOSTA: {r}\n"

if len(texto_final) == 0:
    texto_final = "PERGUNTA: oi\nRESPOSTA: Olá! Eu sou o NEX 3.0.\n"

# --- 1.5 FUNÇÕES NOVAS: DADO E CONTAS ---
def jogar_dado(pergunta):
    # Pega quantos dados: "jogar 2 dados" ou "jogar dado"
    numeros = re.findall(r'\d+', pergunta)
    qtd = int(numeros[0]) if numeros else 1
    if qtd > 10:
        qtd = 10
    if qtd <= 0:
        qtd = 1
    resultados = [random.randint(1, 6) for _ in range(qtd)]
    if qtd == 1:
        return f"Joguei o dado e caiu {resultados[0]}!"
    else:
        return f"Joguei {qtd} dados e caiu: {resultados} - Soma: {sum(resultados)}!"

def fazer_conta(pergunta):
    # Pega só a parte matemática: 2+2, 10*5, 100/4, etc.
    # Aceita: "quanto é 2+2", "calcule 5*5", "2+2", "conta 10-3"
    texto = pergunta.lower()
    texto = texto.replace("quanto é", "").replace("quanto e", "").replace("calcule", "").replace("calcula", "").replace("conta", "").replace("=", "").replace("?", "").strip()
    # Troca x por * e , por .
    texto = texto.replace("x", "*").replace("X", "*").replace(",", ".")
    # Pega só números e sinais
    expressao = "".join(re.findall(r'[0-9\.\+\-\*/\(\) ]', texto)).strip()
    if not expressao or not re.search(r'\d', expressao):
        return None
    # Segurança: só deixa se tiver número e sinal
    if re.search(r'[a-zA-Z_]', expressao):
        return None
    try:
        resultado = eval(expressao, {"__builtins__": {}}, {})
        # Arruma número quebrado: 4.0 vira 4
        if isinstance(resultado, float) and resultado.is_integer():
            resultado = int(resultado)
        return f"{expressao} = {resultado}."
    except:
        return None

# --- 2. MEMÓRIA ---
def procurar_memoria(pergunta):
    pergunta_limpa = pergunta.lower().strip()
    melhor = None
    melhor_score = 0
    for c in conversas_antigas:
        p = c.get("pergunta", "").lower().strip()
        if p == pergunta_limpa:
            return c.get("resposta", "")
        palavras = set(pergunta_limpa.split()) & set(p.split())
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
print("Comandos novos: 'jogar dado', 'jogar 2 dados', 'quanto é 2+2'")
while True:
    pergunta = limpar(input("\nVocê: "))
    if pergunta.lower().strip() == "sair":
        break

    pergunta_low = pergunta.lower()

    # 1º - DADO tem prioridade
    if "dado" in pergunta_low or "rolar" in pergunta_low:
        resposta = jogar_dado(pergunta_low)
    # 2º - CONTA tem prioridade
    elif "quanto" in pergunta_low or "calcule" in pergunta_low or "calcula" in pergunta_low or "conta" in pergunta_low or re.search(r'\d\s*[\+\-\*/x]\s*\d', pergunta_low):
        conta = fazer_conta(pergunta)
        if conta:
            resposta = conta
        else:
            resposta_mem = procurar_memoria(pergunta)
            resposta = resposta_mem if resposta_mem else gerar(pergunta)
    # 3º - MEMÓRIA / IA normal
    else:
        resposta_mem = procurar_memoria(pergunta)
        if resposta_mem:
            resposta = resposta_mem
        else:
            resposta = gerar(pergunta)

    resposta = limpar(resposta)
    print(f"NEX 3.0: {resposta}")
    novas.append({"pergunta": limpar(pergunta), "resposta": limpar(resposta)})

if novas:
    todas = conversas_antigas + novas
    # Salva com limpeza pra nunca mais dar o erro Unicode
    todas_limpo = [{"pergunta": limpar(c.get("pergunta", "")), "resposta": limpar(c.get("resposta", ""))} for c in todas]
    with open(caminho_json, "w", encoding="utf-8", errors="ignore") as f:
        json.dump(todas_limpo, f, ensure_ascii=False, indent=2)
    print(f"\nSalvo! Total agora: {len(todas_limpo)}")
print("NEX 3.0 encerrado!")
