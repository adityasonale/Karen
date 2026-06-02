output "vm_external_ip" {
  description = "External IP of the Karen VM"
  value       = google_compute_address.karen_static_ip.address
}

output "service_account_email" {
  description = "Service account email"
  value       = google_service_account.karen_app.email
}

output "bucket_name" {
  description = "GCS bucket name"
  value       = google_storage_bucket.karen_documents.name
}