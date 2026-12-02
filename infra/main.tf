resource "kubernetes_namespace" "mlops" {
  metadata {
    name = var.namespace
    labels = {
      project    = "project-03-k8s-mlops"
      managed-by = "terraform"
    }
  }
}
