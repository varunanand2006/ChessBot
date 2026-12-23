# What a cloud run of the Slurm cluster needs: a bucket for the tables, a key that can
# only use that bucket, and the pod that runs the controller. The controller rents and
# returns the RTX 5090 workers itself, so they are not in here.

terraform {
  required_version = ">= 1.6"
  required_providers {
    aws    = { source = "hashicorp/aws", version = "~> 5.0" }
    random = { source = "hashicorp/random", version = "~> 3.0" }
    runpod = { source = "runpod/runpod", version = "~> 2.0" }
  }
}

provider "aws" {
  region = var.region
}

provider "runpod" {} # reads RUNPOD_API_KEY

locals {
  tags = { Project = var.name, ManagedBy = "terraform" }
}

# --- Bucket ------------------------------------------------------------------
resource "random_id" "suffix" {
  byte_length = 4
}

# No force_destroy: `terraform destroy` stops at a bucket that still has tables in it.
resource "aws_s3_bucket" "tables" {
  bucket = "${var.name}-${random_id.suffix.hex}"
  tags   = local.tags
}

resource "aws_s3_bucket_public_access_block" "tables" {
  bucket                  = aws_s3_bucket.tables.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

# Pieces of an upload that was cut off are invisible but charged for.
resource "aws_s3_bucket_lifecycle_configuration" "tables" {
  bucket = aws_s3_bucket.tables.id
  rule {
    id     = "drop-unfinished-uploads"
    status = "Enabled"
    filter {}
    abort_incomplete_multipart_upload {
      days_after_initiation = 1
    }
  }
}

# --- The key the machines use ------------------------------------------------
# RunPod machines cannot take on an AWS role, so they get a key. It can list, read and
# write this one bucket, and cannot delete from it.
resource "aws_iam_user" "machines" {
  name = "${var.name}-machines"
  tags = local.tags
}

resource "aws_iam_user_policy" "machines" {
  name = "tables"
  user = aws_iam_user.machines.name
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      { Effect = "Allow", Action = "s3:ListBucket", Resource = aws_s3_bucket.tables.arn },
      { Effect = "Allow", Action = ["s3:GetObject", "s3:PutObject"], Resource = "${aws_s3_bucket.tables.arn}/*" },
    ]
  })
}

resource "aws_iam_access_key" "machines" {
  user = aws_iam_user.machines.name
}

# --- Controller --------------------------------------------------------------
resource "random_bytes" "munge_key" {
  length = 128
}

# With run=false there is only the bucket and its key, and no paid pod. The controller
# deletes its own pod when it is done, so set run=false afterwards, or the next apply
# starts another run. That would be harmless: finished tables are skipped.
resource "runpod_pod" "controller" {
  count           = var.run ? 1 : 0
  name            = "${var.name}-controller"
  image           = var.image
  gpu_type_id     = var.controller_gpu
  gpu_count       = 1
  cloud           = "SECURE"
  data_center_ids = var.controller_data_centers
  disk            = 20

  # Slurm's machines must reach each other. RunPod only offers its private network to
  # GPU pods, which is why the controller has a GPU it never uses.
  global_networking = true

  # The argument for the image's own entry point (tb_start.py).
  args = "controller"

  env = {
    # The account key can create pods, so it stays out of Terraform's state: this is the
    # name of a RunPod secret, which RunPod fills in when the pod starts.
    TB_RUNPOD_KEY         = "{{ RUNPOD_SECRET_${var.runpod_key_secret} }}"
    TB_STORE              = "s3://${aws_s3_bucket.tables.bucket}/v1"
    TB_IMAGE              = var.image
    TB_SUBMIT             = var.submit
    TB_WORKERS            = tostring(var.max_workers)
    TB_GPU                = var.worker_gpu
    TB_DATA_CENTERS       = join(",", var.worker_data_centers)
    TB_MAX_HOURS          = tostring(var.max_hours)
    TB_MUNGE_KEY          = random_bytes.munge_key.base64
    AWS_ACCESS_KEY_ID     = aws_iam_access_key.machines.id
    AWS_SECRET_ACCESS_KEY = aws_iam_access_key.machines.secret
    AWS_DEFAULT_REGION    = var.region
  }
}
