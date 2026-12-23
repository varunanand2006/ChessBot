variable "name" {
  description = "Prefix for everything that is created."
  type        = string
  default     = "chess-tb"
}

variable "region" {
  description = "AWS region of the bucket. Frankfurt is near RunPod's 5090s in Romania and Czechia."
  type        = string
  default     = "eu-central-1"
}

variable "run" {
  description = "Start the controller, which starts the work. False creates only the bucket and its key."
  type        = bool
  default     = false
}

variable "submit" {
  description = "Arguments for tb_submit.py: --men 5 for all 145 tables, or table names."
  type        = string
  default     = "KRPKR"
}

variable "max_workers" {
  description = "Most RTX 5090s rented at once."
  type        = number
  default     = 2
}

variable "max_hours" {
  description = "Everything is shut down this long after the controller started, finished or not."
  type        = number
  default     = 2
}

variable "image" {
  description = "Built by .github/workflows/tb-image.yml. RunPod must be able to download it."
  type        = string
  default     = "ghcr.io/varunanand2006/chess-tb:latest"
}

variable "controller_gpu" {
  description = "GPU type of the controller pod. The GPU is not used."
  type        = string
  default     = "NVIDIA RTX A5000"
}

variable "worker_gpu" {
  description = "GPU type of the workers."
  type        = string
  default     = "NVIDIA GeForce RTX 5090"
}

# The private network reaches across data centers, so the two lists may differ.
variable "controller_data_centers" {
  description = "RunPod data centers for the controller. They must have private networking."
  type        = list(string)
  default     = ["EU-SE-1", "EU-RO-1", "EU-CZ-1"]
}

variable "worker_data_centers" {
  description = "RunPod data centers for the workers. They must have private networking."
  type        = list(string)
  default     = ["EU-RO-1", "EU-CZ-1", "EUR-IS-2"]
}

variable "runpod_key_secret" {
  description = "Name of the RunPod secret that holds an API key allowed to manage pods."
  type        = string
  default     = "chess_tb_runpod_key"
}
