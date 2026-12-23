output "store" {
  description = "Where the tables, logs and samples go."
  value       = "s3://${aws_s3_bucket.tables.bucket}/v1"
}

output "controller" {
  description = "Controller pod, and its price per hour."
  value       = [for p in runpod_pod.controller : format("%s at $%s per hour", p.id, p.cost)]
}
