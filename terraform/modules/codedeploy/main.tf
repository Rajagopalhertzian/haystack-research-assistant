# CodeDeploy for ECS Blue/Green Deployments

resource "aws_codedeploy_app" "main" {
  name             = var.application_name
  compute_platform = "ECS"
}

resource "aws_codedeploy_deployment_group" "main" {
  app_name               = aws_codedeploy_app.main.name
  deployment_group_name  = var.deployment_group_name
  service_role_arn       = var.service_role_arn
  deployment_config_name = var.deployment_config_name

  auto_rollback_configuration {
    enabled = var.auto_rollback_configuration.enabled
    events  = var.auto_rollback_configuration.events
  }

  deployment_style {
    deployment_type = "BLUE_GREEN"
    deployment_option = "WITH_TRAFFIC_CONTROL"
  }

  load_balancer_info {
    target_group_pair_info {
      prod_traffic_route {
        listener_arns = [var.prod_listener_arn]
      }

      target_group {
        name = var.load_balancer_info.target_group_blue
      }

      target_group {
        name = var.load_balancer_info.target_group_green
      }
    }
  }

  ecs_service {
    service_name = var.ecs_service_name
    cluster_name = var.ecs_cluster_name
  }

  blue_green_deployment_configuration {
    terminate_blue_instances_on_deployment_success {
      action                           = "TERMINATE"
      termination_wait_time_in_minutes = 5
    }

    deployment_ready_option {
      action_on_timeout = "CONTINUE_DEPLOYMENT"
    }

    green_fleet_provisioning_option {
      action = "COPY_AUTO_SCALING_GROUP"
    }
  }

  alarm_configuration {
    enabled           = true
    ignore_poll_alarm_failure = false
    alarms            = var.alarm_arns
  }
}

output "deployment_group_id" {
  value = aws_codedeploy_deployment_group.main.id
}