# KeyMind – Deployment Guide

This guide covers the top methods to deploy **KeyMind** online for free or in production.

---

## 🚀 Option 1: Render.com (Recommended – Free & Easiest)

Render provides free hosting with automatic HTTPS and direct GitHub integration.

### Steps:
1. **Push your code to GitHub:**
   ```bash
   git init
   git add .
   git commit -m "Initial commit for KeyMind Flask deployment"
   git branch -M main
   git remote add origin https://github.com/<your-username>/<your-repo-name>.git
   git push -u origin main
   ```

2. **Create a Web Service on Render:**
   - Go to [render.com](https://render.com) and sign in.
   - Click **New +** &rarr; **Web Service**.
   - Connect your GitHub repository.

3. **Configure Settings:**
   - **Name:** `keymind-nlp`
   - **Region:** Any (e.g., Oregon or Frankfurt)
   - **Branch:** `main`
   - **Runtime:** `Python 3`
   - **Build Command:**
     ```bash
     pip install -r requirements.txt && python -c "import nltk; nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('averaged_perceptron_tagger')"
     ```
   - **Start Command:**
     ```bash
     gunicorn --bind 0.0.0.0:$PORT app:app
     ```
   - **Plan:** Free

4. Click **Deploy Web Service**. Render will build and provide your live public URL (e.g. `https://keymind-nlp.onrender.com`).

---

## 🚆 Option 2: Railway.app (Free / Low Cost & Fast)

Railway automatically detects Python and uses the included `Procfile`.

### Steps:
1. Push code to GitHub.
2. Go to [railway.app](https://railway.app) &rarr; **New Project** &rarr; **Deploy from GitHub repo**.
3. Railway automatically detects Python, installs `requirements.txt`, and executes `Procfile`:
   ```bash
   web: gunicorn app:app
   ```
4. In **Settings** &rarr; **Domains**, click **Generate Domain** to get your public URL.

---

## 🐳 Option 3: Docker Deployment (Any Cloud: AWS, GCP, Azure, DigitalOcean)

The project includes a ready-to-use `Dockerfile`.

### Build & Run Locally:
```bash
# Build Docker image
docker build -t keymind:latest .

# Run container
docker run -p 5000:5000 keymind:latest
```
Visit `http://localhost:5000`.

### Deploy to Google Cloud Run / AWS ECS / DigitalOcean App Platform:
1. Push the Docker image to your container registry (Docker Hub, AWS ECR, or GCP Artifact Registry).
2. Deploy the container with Port `5000`.

---

## ⚡ Option 4: Production Local / College LAN Server (Waitress)

If presenting at your university or demoing on a local WiFi network without external internet:

### On Windows (using Waitress):
```powershell
pip install waitress
waitress-serve --host=0.0.0.0 --port=5000 app:app
```
Anyone connected to the same WiFi or college LAN can access it via your IP:
`http://<YOUR_LOCAL_IP>:5000` (e.g. `http://192.168.1.24:5000`).

---

## ⚙️ Environment Variables (Optional)
- `PORT`: Specifies the listening port (defaults to `5000`).
