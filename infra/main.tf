terraform {
  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 5.0"
    }
  }
}

provider "google" {
  project = var.project_id
  region  = var.region
  zone    = var.zone
}

# ─── Service Account ───────────────────────────────────────────────
resource "google_service_account" "karen_app" {
  account_id   = "karen-app"
  display_name = "Karen Application Service Account"
}

resource "google_project_iam_member" "karen_storage_admin" {
  project = var.project_id
  role    = "roles/storage.objectAdmin"
  member  = "serviceAccount:${google_service_account.karen_app.email}"
}

# ─── Cloud Storage Bucket ──────────────────────────────────────────
resource "google_storage_bucket" "karen_documents" {
  name     = var.bucket_name
  location = var.region

  force_destroy = false
}

# ─── Firewall Rule ─────────────────────────────────────────────────
resource "google_compute_firewall" "allow_karen_api" {
  name    = "allow-karen-api"
  network = "default"

  allow {
    protocol = "tcp"
    ports    = ["8000"]
  }

  source_ranges = ["0.0.0.0/0"]
  target_tags   = ["karen"]
}

# ─── Static IP ─────────────────────────────────────────────────────
resource "google_compute_address" "karen_static_ip" {
  name   = "karen-static-ip"
  region = var.region
}

# ─── VM Instance ───────────────────────────────────────────────────
resource "google_compute_instance" "karen" {
  name         = var.vm_name
  machine_type = var.machine_type
  zone         = var.zone

  tags = ["karen"]

  boot_disk {
    initialize_params {
      image = "ubuntu-os-cloud/ubuntu-2204-lts"
      size  = 40
    }
  }

  network_interface {
    network = "default"
    access_config {
      nat_ip = google_compute_address.karen_static_ip.address
    }
  }

  service_account {
    email  = google_service_account.karen_app.email
    scopes = ["cloud-platform"]
  }

  metadata_startup_script = <<-EOF
    #!/bin/bash
    apt-get update
    apt-get install -y docker.io docker-compose-plugin git
    systemctl start docker
    systemctl enable docker
    usermod -aG docker ubuntu
  EOF
}