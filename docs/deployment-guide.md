# Cloud Deployment Guide

A step-by-step reference for deploying a Dockerized application on any cloud VM (GCP, AWS EC2, Azure VM).

---

## Prerequisites
- A Dockerized application with a `Dockerfile` and `docker-compose.yml`
- A GitHub repository with your code
- A cloud account (GCP, AWS, or Azure)

---

## Step 1 — Create a VM

### GCP (Compute Engine)
- Go to **Compute Engine → VM Instances → Create Instance**
- Name: anything you like
- Region: closest to your users
- Machine type: `e2-medium` (2 vCPU, 4GB RAM) — good for small apps
- Boot disk: `Ubuntu 22.04 LTS`, 20GB minimum (40GB recommended if using ML packages)
- Firewall: check **Allow HTTP** and **Allow HTTPS**
- Click **Create**

### AWS (EC2)
- Go to **EC2 → Launch Instance**
- AMI: `Ubuntu 22.04 LTS`
- Instance type: `t2.medium`
- Security group: allow ports 22 (SSH), 80, 443, and your app port

### Azure (Virtual Machine)
- Go to **Virtual Machines → Create**
- Image: `Ubuntu 22.04 LTS`
- Size: `Standard_B2s`
- Allow ports 22, 80, 443, and your app port

---

## Step 2 — Open Application Port in Firewall

Your app runs on a custom port (e.g. 8000). You need to open it explicitly.

### GCP
- Go to **VPC Network → Firewall → Create Firewall Rule**
- Targets: All instances in the network
- Source IP ranges: `0.0.0.0/0`
- Protocols and ports: TCP → your app port (e.g. `8000`)

### AWS
- Go to your instance's **Security Group → Inbound Rules → Add Rule**
- Type: Custom TCP, Port: your app port, Source: `0.0.0.0/0`

### Azure
- Go to your VM → **Networking → Add inbound port rule**
- Destination port: your app port, Protocol: TCP

---

## Step 3 — SSH into the VM

### GCP
Click the **SSH** button next to your VM in the console (browser-based terminal).

### AWS
```bash
ssh -i your-key.pem ubuntu@<external-ip>
```

### Azure
```bash
ssh azureuser@<external-ip>
```

---

## Step 4 — Install Docker

```bash
sudo apt-get update
sudo apt-get install -y docker.io
sudo systemctl start docker
sudo systemctl enable docker
sudo usermod -aG docker $USER
newgrp docker
```

---

## Step 5 — Install Docker Compose

```bash
sudo curl -L "https://github.com/docker/compose/releases/latest/download/docker-compose-$(uname -s)-$(uname -m)" -o /usr/local/bin/docker-compose
sudo chmod +x /usr/local/bin/docker-compose
docker-compose --version
```

---

## Step 6 — Clone Your Repository

```bash
git clone https://<your-username>:<your-pat>@github.com/<your-username>/<repo>.git
cd <repo>
```

> **Note:** GitHub no longer supports password authentication. Use a Personal Access Token (PAT).
> Generate one at: **GitHub → Settings → Developer Settings → Personal Access Tokens → Tokens (classic)**
> Scopes needed: `repo`

---

## Step 7 — Set Up Environment Variables

```bash
nano .env
```

Add your secrets:
```
GROQ_API_KEY=your_key_here
ANY_OTHER_SECRET=value
```

Save with `Ctrl+X → Y → Enter`.

---

## Step 8 — Run the Application

```bash
docker-compose up --build -d
```

- `--build` — builds the images fresh
- `-d` — runs in background (detached mode)

Check containers are running:
```bash
docker ps
```

Check logs if something goes wrong:
```bash
docker logs <container-name>
```

---

## Step 9 — Verify

```bash
curl http://localhost:<port>
```

Then open in browser:
```
http://<external-ip>:<port>/docs
```

---

## Common Issues & Fixes

| Error | Fix |
|-------|-----|
| `No space left on device` | Run `docker system prune -a` to clear unused images/cache |
| `Permission denied` on data directory | Run `sudo chown -R $USER:$USER data` |
| `Invalid directory` error | Create missing directories: `mkdir -p data/documents data/vdbs/me` |
| `Connection refused` from browser | Check firewall rules — port may not be open |
| `Authentication failed` on git clone | Use PAT token instead of password |
| Hash mismatch on pip install | Add `--trusted-host` flags — likely SSL inspection on network |

---

## Managing the VM

```bash
# Start containers (after VM restart)
docker-compose up -d

# Stop containers
docker-compose down

# Restart a specific container
docker-compose restart <service-name>

# View logs
docker logs <container-name>
docker logs <container-name> --tail 50   # last 50 lines

# Check running containers
docker ps

# Free up disk space
docker system prune -a
```

> **Cost tip:** Stop the VM when not in use to save credits.
> GCP: Compute Engine → VM Instances → Stop
> The disk is retained, containers will need to be started manually when you restart the VM.

---

## Updating the Application

When you push new code and want to redeploy:

```bash
cd <repo>
git pull
docker-compose up --build -d
```

---

## Step 10 — Set Up CD (Continuous Deployment)

CD automatically deploys to your VM every time you push to `main` and the build passes.

### 1. Generate an SSH key pair (on your local machine)

```bash
ssh-keygen -t ed25519 -C "github-actions-deploy" -f ~/.ssh/github_deploy
```
Press Enter for no passphrase.

### 2. Add the public key to your VM

On your local machine:
```bash
cat ~/.ssh/github_deploy.pub
```

On the VM:
```bash
mkdir -p ~/.ssh
chmod 700 ~/.ssh
echo "paste-public-key-here" >> ~/.ssh/authorized_keys
chmod 600 ~/.ssh/authorized_keys
```

### 3. Add secrets to GitHub

Go to: **GitHub repo → Settings → Secrets and variables → Actions → New repository secret**

| Secret Name | Value |
|-------------|-------|
| `GCP_SSH_PRIVATE_KEY` | contents of `~/.ssh/github_deploy` (include header and footer) |
| `GCP_VM_IP` | your VM's external IP |
| `GCP_VM_USER` | your VM username |

### 4. Create the GitHub Actions workflow

Create `.github/workflows/cicd.yml`:

```yaml
name: CI/CD Pipeline

on:
  push:
    branches:
      - main
  pull_request:
    branches:
      - main

jobs:
  build:
    runs-on: ubuntu-latest

    steps:
      - name: Checkout code
        uses: actions/checkout@v4.2.2

      - name: Set up Docker Buildx
        uses: docker/setup-buildx-action@v3.10.0

      - name: Build Docker image
        uses: docker/build-push-action@v6
        with:
          context: .
          push: false
          tags: <your-app>:latest
          cache-from: type=gha
          cache-to: type=gha,mode=max

  deploy:
    runs-on: ubuntu-latest
    needs: build
    if: github.event_name == 'push' && github.ref == 'refs/heads/main'

    steps:
      - name: Deploy to VM
        uses: appleboy/ssh-action@v1.0.3
        with:
          host: ${{ secrets.GCP_VM_IP }}
          username: ${{ secrets.GCP_VM_USER }}
          key: ${{ secrets.GCP_SSH_PRIVATE_KEY }}
          script: |
            cd <your-repo>
            git pull
            docker-compose up --build -d
```

### How it works
- `needs: build` — deploy only runs if build passes
- `if: github.event_name == 'push'` — deploy only runs on push to main, not on pull requests
- On every push: code is pulled on the VM and containers are rebuilt automatically

---

## Common Issues & Fixes

| Error | Fix |
|-------|-----|
| `No space left on device` | Run `docker system prune -a` to clear unused images/cache |
| `Permission denied` on data directory | Run `sudo chown -R $USER:$USER data` |
| `Invalid directory` error | Create missing directories: `mkdir -p data/documents data/vdbs` |
| `Connection refused` from browser | Check firewall rules — port may not be open |
| `Authentication failed` on git clone | Use PAT token instead of password |
| `Hash mismatch` on pip install | Add `--trusted-host` flags — likely SSL inspection on network |
| `ssh: no key found` | Private key pasted incorrectly — include `-----BEGIN/END OPENSSH PRIVATE KEY-----` |
| `no supported methods remain` | Public key not in VM's `~/.ssh/authorized_keys` |

---

## Managing the VM

```bash
# Start containers (after VM restart)
docker-compose up -d

# Stop containers
docker-compose down

# Restart a specific container
docker-compose restart <service-name>

# View logs
docker logs <container-name>
docker logs <container-name> --tail 50   # last 50 lines

# Check running containers
docker ps

# Free up disk space
docker system prune -a
```

> **Cost tip:** Stop the VM when not in use to save credits.
> GCP: Compute Engine → VM Instances → Stop
> The disk is retained, containers will need to be started manually when you restart the VM.

---

## Updating the Application (Manual)

```bash
cd <repo>
git pull
docker-compose up --build -d
```

With CD set up, this happens automatically on every push to `main`.

---

## gcloud CLI Setup

Manage your GCP VM from the terminal without opening the browser.

### Install

Download from: **https://cloud.google.com/sdk/docs/install**

Run the installer and follow the setup wizard.

### Authenticate

```powershell
gcloud auth login
```

Opens a browser — log in with your GCP account.

### Set your project

```powershell
gcloud projects list                        # find your project ID
gcloud config set project YOUR_PROJECT_ID
```

### Common commands

```powershell
# List VMs
gcloud compute instances list

# Start / Stop VM
gcloud compute instances start <vm-name> --zone <zone>
gcloud compute instances stop <vm-name> --zone <zone>

# SSH into VM as specific user
gcloud compute ssh <username>@<vm-name> --zone <zone>

# Copy a file from local to VM
gcloud compute scp localfile.txt <username>@<vm-name>:~/<path>/ --zone <zone>

# Check current config
gcloud config list
```

> **Tip:** Always pass `--zone` explicitly instead of setting a default — it makes commands easier to understand and avoids targeting the wrong VM.

---

## LLMOps — LangSmith Observability

Add tracing to any LangChain/LangGraph app in 3 env vars — no code changes needed.

### Setup

1. Sign up at **https://smith.langchain.com**
2. Go to **Settings → API Keys → Create API Key**
3. Add to your `.env` (both locally and on the VM):

```
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=your_api_key
LANGCHAIN_PROJECT=your-project-name
```

Every LLM call is now automatically traced and visible at smith.langchain.com.

---

## Next Steps
- **GCP IAM** — service accounts and permissions
- **Cloud Storage** — store files independently of the VM
- **Domain + HTTPS** — point a domain to your external IP, add SSL with nginx + certbot
