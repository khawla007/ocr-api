"""
Hardware Detection and Optimization Module

Automatically detects GPU availability and optimizes processing
based on available hardware resources.
"""

import psutil
import os
from typing import Dict, Any


def get_system_info() -> Dict[str, Any]:
    """Get comprehensive system information for optimization"""
    try:
        cpu_count = psutil.cpu_count(logical=True)
        physical_cores = psutil.cpu_count(logical=False)
        memory_gb = psutil.virtual_memory().total / (1024**3)

        return {
            "cpu_cores": cpu_count,
            "physical_cores": physical_cores,
            "total_memory_gb": round(memory_gb, 2),
            "available_memory_gb": round(psutil.virtual_memory().available / (1024**3), 2),
            "platform": os.name
        }
    except Exception as e:
        print(f"Error getting system info: {e}")
        return {"cpu_cores": 4, "total_memory_gb": 8.0}  # Conservative defaults


def check_gpu_availability() -> Dict[str, Any]:
    """
    Check if GPU is available for PaddleOCR processing

    Returns:
        Dict with GPU availability information and optimization settings
    """
    gpu_info = {
        "available": False,
        "device": "cpu",
        "reason": "",
        "optimization_settings": {}
    }

    try:
        # Try to import paddle and check CUDA availability
        import paddle

        # Check if Paddle was compiled with CUDA support
        if paddle.is_compiled_with_cuda():
            try:
                # Test GPU availability
                place = paddle.CUDAPlace(0)
                test_tensor = paddle.to_tensor([1.0, 2.0, 3.0])

                # Move to GPU and test computation
                gpu_tensor = test_tensor.cuda()
                _ = gpu_tensor * 2  # Test computation

                gpu_info.update({
                    "available": True,
                    "device": "gpu",
                    "reason": "CUDA GPU detected and working",
                    "gpu_count": paddle.device.cuda.device_count(),
                    "gpu_name": paddle.device.cuda.get_device_name(0) if paddle.device.cuda.device_count() > 0 else "Unknown"
                })

                # Get GPU memory info
                try:
                    import pynvml
                    pynvml.nvmlInit()
                    handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                    meminfo = pynvml.nvmlDeviceGetMemoryInfo(handle)
                    gpu_info["gpu_memory_gb"] = round(meminfo.total / (1024**3), 2)
                    gpu_info["gpu_memory_free_gb"] = round(meminfo.free / (1024**3), 2)
                except ImportError:
                    gpu_info["gpu_memory_gb"] = "Unknown (pynvml not installed)"
                except Exception as e:
                    gpu_info["gpu_memory_gb"] = f"Error: {e}"

            except Exception as gpu_error:
                gpu_info["reason"] = f"CUDA available but GPU test failed: {str(gpu_error)}"
        else:
            gpu_info["reason"] = "PaddlePaddle not compiled with CUDA support"

    except ImportError:
        gpu_info["reason"] = "PaddlePaddle not installed"
    except Exception as e:
        gpu_info["reason"] = f"Error checking GPU: {str(e)}"

    # Set optimization settings based on hardware
    system_info = get_system_info()

    if gpu_info["available"]:
        gpu_info["optimization_settings"] = {
            "use_gpu": True,
            "batch_size": 8,
            "num_threads": 1,  # GPU handles parallelism
            "precision": "fp32",
            "memory_limit_gb": min(4, gpu_info.get("gpu_memory_gb", 2) * 0.8) if isinstance(gpu_info.get("gpu_memory_gb"), (int, float)) else 2
        }
    else:
        # CPU optimization settings
        cpu_cores = system_info["cpu_cores"]
        gpu_info["optimization_settings"] = {
            "use_gpu": False,
            "batch_size": max(1, min(4, cpu_cores // 2)),
            "num_threads": max(2, cpu_cores - 1),
            "precision": "fp32",
            "memory_limit_gb": min(2, system_info["available_memory_gb"] * 0.6)
        }

    return gpu_info


def get_optimal_device() -> str:
    """Get the optimal device for OCR processing ('gpu' or 'cpu')"""
    gpu_info = check_gpu_availability()
    return gpu_info["device"]


def get_optimal_batch_size() -> int:
    """Get optimal batch size based on available hardware"""
    gpu_info = check_gpu_availability()
    return gpu_info["optimization_settings"]["batch_size"]


def print_system_info():
    """Print system information for debugging"""
    print("=== System Information ===")
    system_info = get_system_info()
    for key, value in system_info.items():
        print(f"{key}: {value}")

    print("\n=== GPU Information ===")
    gpu_info = check_gpu_availability()
    for key, value in gpu_info.items():
        print(f"{key}: {value}")
    print("=" * 30)


if __name__ == "__main__":
    # Test the module
    print_system_info()