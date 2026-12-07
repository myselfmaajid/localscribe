# Deploying VeriScholar Online (Mobile & Remote Access)

VeriScholar now supports `VERISCHOLAR_ADMIN_PASSWORD` in `.env` so you can safely host it online and use it from your mobile phone without exposing your API keys.

> **Important:** Always set `VERISCHOLAR_ADMIN_PASSWORD=your-strong-passcode` before exposing VeriScholar to the public internet. Leaving it unset keeps local open mode (`127.0.0.1`).

---

## Option A: Oracle Cloud Always Free ARM VPS (12 GB RAM, 24/7, $0/month)

1. Launch an **Ubuntu 22.04 / 24.04 (Ampere ARM, 2 OCPU, 12 GB RAM)** instance in Oracle Cloud.
2. Open port `8000` (or `80`/`443` if using Caddy) in Oracle **VCN Security List** and Ubuntu firewall (`sudo ufw allow 8000/tcp`).
3. Install Docker on the VM:
   ```bash
   sudo apt update && sudo apt install -y docker.io git
   sudo systemctl enable --now docker
   ```
4. Clone your repo and create `.env`:
   ```bash
   git clone https://github.com/myselfmaajid/localscribe.git
   cd localscribe/verischolar
   cp .env.example .env 2>/dev/null || touch .env
   nano .env
   ```
   Add your keys + passcode inside `.env`:
   ```env
   VERISCHOLAR_ADMIN_PASSWORD=choose-a-strong-passcode
   GEMINI_API_KEY=...
   GROQ_API_KEY=...
   MISTRAL_API_KEY=...
   SERPER_API_KEY=...
   TAVILY_API_KEY=...
   CORE_API_KEY=...
   ```
5. Build and start VeriScholar 24/7 (persisting jobs & HuggingFace cache across restarts):
   ```bash
   sudo docker build -t verischolar .
   sudo docker run -d --name verischolar --restart unless-stopped \
     -p 8000:8000 \
     --env-file .env \
     -v $(pwd)/app/data:/app/app/data \
     -v $(pwd)/hf_cache:/app/hf_cache \
     verischolar
   ```
6. Open `http://<YOUR_ORACLE_PUBLIC_IP>:8000` on your mobile browser, enter your `VERISCHOLAR_ADMIN_PASSWORD`, and generate/download PDF & `.docx` reports for WhatsApp clients.
   *(Tip: Put `cloudflared tunnel --url http://127.0.0.1:8000` or **Caddy** in front for free automatic HTTPS.)*

---

## Option B: Instant Mobile Access From Your Windows Laptop Today ($0, 2 Minutes)

1. Add `VERISCHOLAR_ADMIN_PASSWORD=your-strong-passcode` to `verischolar/.env`.
2. Start VeriScholar locally on port `8000`.
3. Install **Cloudflare Tunnel** (`winget install Cloudflare.cloudflared`) and run:
   ```powershell
   cloudflared tunnel --url http://127.0.0.1:8000
   ```
4. Open the generated `https://*.trycloudflare.com` URL on your phone and sign in with your passcode.

---

## Option C: Hugging Face Spaces (`CPU Basic`, 16 GB RAM, Free)

1. Create a Space (`CPU Basic` 16 GB RAM, **Private** visibility recommended).
2. Add your API keys + `VERISCHOLAR_ADMIN_PASSWORD` under **Space Settings → Variables and Secrets**.
3. Set `PORT=7860` (matching the `EXPOSE 7860` and `${PORT:-8000}` CMD in `Dockerfile`).
