variable "project_id" {
  description = "GCP Project ID"
  type        = string
}

variable "region" {
  description = "GCP Region"
  type        = string
  default     = "asia-south1"
}

variable "zone" {
  description = "GCP Zone"
  type        = string
  default     = "asia-south1-c"
}

variable "vm_name" {
  description = "Name of the VM instance"
  type        = string
  default     = "karen"
}

variable "machine_type" {
  description = "GCP machine type"
  type        = string
  default     = "e2-medium"
}

variable "bucket_name" {
  description = "GCS bucket name for documents"
  type        = string
}