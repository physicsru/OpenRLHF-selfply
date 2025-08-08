#!/usr/bin/env python3
"""
Test VLLM installation with Qwen3-4B model
"""

import sys
import os
import time


def test_vllm_basic_import():
    """Test basic VLLM imports"""
    print("🔍 Testing VLLM basic imports...")
    try:
        import vllm
        print(f"✅ VLLM version: {vllm.__version__}")
        
        from vllm import LLM, SamplingParams
        print("✅ Basic VLLM classes imported successfully")
        
        from vllm.engine.async_llm_engine import AsyncLLMEngine 
        print("✅ VLLM V1 AsyncLLMEngine imported successfully")
        
        return True
    except Exception as e:
        print(f"❌ VLLM import failed: {e}")
        return False


def test_cuda_availability():
    """Test CUDA availability"""
    print("\n🔍 Testing CUDA availability...")
    try:
        import torch
        print(f"✅ PyTorch version: {torch.__version__}")
        print(f"✅ CUDA available: {torch.cuda.is_available()}")
        print(f"✅ CUDA version: {torch.version.cuda}")
        print(f"✅ GPU count: {torch.cuda.device_count()}")
        
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            print(f"   GPU {i}: {props.name} ({props.total_memory // 1024**3} GB)")
        
        return True
    except Exception as e:
        print(f"❌ CUDA test failed: {e}")
        return False


def test_vllm_simple_inference():
    """Test simple VLLM inference with Qwen3-4B"""
    print("\n🔍 Testing VLLM simple inference...")
    
    try:
        from vllm import LLM, SamplingParams
        
        print("🚀 Loading Qwen3-4B model...")
        start_time = time.time()
        
        # Simple configuration
        llm = LLM(
            model="Qwen/Qwen3-4B",
            tensor_parallel_size=1,  # Single GPU for testing
            trust_remote_code=True,
            dtype="bfloat16",
            max_model_len=1024,
            gpu_memory_utilization=0.8,
            enforce_eager=True,  # Disable CUDA graph for testing
        )
        
        load_time = time.time() - start_time
        print(f"✅ Model loaded in {load_time:.2f} seconds")
        
        # Test simple generation
        print("🧪 Testing text generation...")
        sampling_params = SamplingParams(
            temperature=0.8,
            top_p=0.9,
            max_tokens=50
        )
        
        prompts = [
            "Hello, how are you?",
            "What is the capital of France?",
            "Explain what is machine learning in simple terms."
        ]
        
        start_time = time.time()
        outputs = llm.generate(prompts, sampling_params)
        gen_time = time.time() - start_time
        
        print(f"✅ Generated {len(outputs)} responses in {gen_time:.2f} seconds")
        
        # Show results
        for i, output in enumerate(outputs):
            prompt = output.prompt
            generated_text = output.outputs[0].text
            print(f"\n📝 Prompt {i+1}: {prompt}")
            print(f"🤖 Response: {generated_text}")
        
        print("\n✅ VLLM inference test completed successfully!")
        return True
        
    except Exception as e:
        print(f"❌ VLLM inference test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_vllm_multi_gpu():
    """Test VLLM with multiple GPUs"""
    print("\n🔍 Testing VLLM multi-GPU setup...")
    
    try:
        import torch
        gpu_count = torch.cuda.device_count()
        
        if gpu_count < 2:
            print("⚠️  Only 1 GPU available, skipping multi-GPU test")
            return True
            
        from vllm import LLM, SamplingParams
        
        print(f"🚀 Testing with {min(gpu_count, 4)} GPUs...")
        tensor_parallel_size = min(gpu_count, 4)
        
        llm = LLM(
            model="Qwen/Qwen3-4B", 
            tensor_parallel_size=tensor_parallel_size,
            trust_remote_code=True,
            dtype="bfloat16",
            max_model_len=1024,
            gpu_memory_utilization=0.7,
            enforce_eager=True,
        )
        
        sampling_params = SamplingParams(temperature=0.8, max_tokens=30)
        outputs = llm.generate(["Hello world!"], sampling_params)
        
        print(f"✅ Multi-GPU test successful with {tensor_parallel_size} GPUs")
        print(f"🤖 Response: {outputs[0].outputs[0].text}")
        
        return True
        
    except Exception as e:
        print(f"❌ Multi-GPU test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    print("🎯 VLLM + Qwen3-4B Installation Test")
    print("=" * 50)
    
    # Set environment for testing
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    #os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    
    tests = [
        ("Basic VLLM Import", test_vllm_basic_import),
        ("CUDA Availability", test_cuda_availability), 
        ("Simple Inference", test_vllm_simple_inference),
        ("Multi-GPU Setup", test_vllm_multi_gpu),
    ]
    
    results = []
    for test_name, test_func in tests:
        print(f"\n{'='*20} {test_name} {'='*20}")
        try:
            result = test_func()
            results.append((test_name, result))
        except KeyboardInterrupt:
            print("\n⏹️  Test interrupted by user")
            break
        except Exception as e:
            print(f"❌ {test_name} failed with unexpected error: {e}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "="*50)
    print("📊 TEST SUMMARY")
    print("="*50)
    
    passed = 0
    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{status} {test_name}")
        if result:
            passed += 1
    
    total = len(results)
    print(f"\n🎯 Overall: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! VLLM is ready for training.")
        return 0
    else:
        print("⚠️  Some tests failed. Please check the errors above.")
        return 1


if __name__ == "__main__":
    sys.exit(main())