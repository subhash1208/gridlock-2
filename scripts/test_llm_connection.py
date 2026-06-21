"""
Test script for LLM API connections.
Tests both Gemini and DeepSeek — lists available models, tests generation.
Run: python scripts/test_llm_connection.py
"""

import json
import os
import sys
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

# Load keys from .env or frontend/.env.local
def load_keys() -> dict[str, str]:
    keys: dict[str, str] = {}
    
    # Check frontend/.env.local first
    env_local = Path("frontend/.env.local")
    if env_local.exists():
        for line in env_local.read_text().splitlines():
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                keys[k.strip()] = v.strip()
    
    # Check root .env
    env_root = Path(".env")
    if env_root.exists():
        for line in env_root.read_text().splitlines():
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                if k.strip() not in keys:  # don't override .env.local
                    keys[k.strip()] = v.strip()
    
    return keys


def test_gemini_list_models(api_key: str) -> None:
    """List all available Gemini models for this API key."""
    print("\n" + "=" * 60)
    print("TEST 1: Gemini — List Available Models")
    print("=" * 60)
    
    url = f"https://generativelanguage.googleapis.com/v1beta/models?key={api_key}"
    
    try:
        req = Request(url)
        with urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode())
            models = data.get("models", [])
            print(f"\n✅ SUCCESS — {len(models)} models available:\n")
            for m in models:
                name = m.get("name", "")
                display = m.get("displayName", "")
                methods = m.get("supportedGenerationMethods", [])
                if "generateContent" in methods:
                    print(f"  📌 {name:<45} ({display})")
            print(f"\n  Total with generateContent: {sum(1 for m in models if 'generateContent' in m.get('supportedGenerationMethods', []))}")
    except HTTPError as e:
        body = e.read().decode()[:300]
        print(f"\n❌ FAILED — HTTP {e.code}")
        print(f"  Response: {body}")
        if e.code == 429:
            print("\n  💡 FIX: The Generative Language API may not be enabled on your project.")
            print("     Go to: https://console.cloud.google.com/apis/library/generativelanguage.googleapis.com")
            print("     Click 'Enable' for your project.")
            print("     OR get a key from: https://aistudio.google.com/apikey (auto-enables API)")
    except URLError as e:
        print(f"\n❌ NETWORK ERROR: {e.reason}")


def test_gemini_generate(api_key: str, model: str = "gemini-2.5-flash") -> None:
    """Test text generation with a specific Gemini model."""
    print(f"\n{'=' * 60}")
    print(f"TEST 2: Gemini — Generate Content ({model})")
    print("=" * 60)
    
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    
    payload = json.dumps({
        "contents": [{"parts": [{"text": "Say hello in one sentence."}]}],
        "generationConfig": {"maxOutputTokens": 800}
    }).encode()
    
    try:
        req = Request(url, data=payload, headers={"Content-Type": "application/json"})
        with urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode())
            parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
            text = "".join(p.get("text", "") for p in parts).strip()
            
            if not text:
                finish_reason = data.get("candidates", [{}])[0].get("finishReason", "UNKNOWN")
                text = f"[No text output. Finish Reason: {finish_reason}]"
                
            model_version = data.get("modelVersion", "unknown")
            print(f"\n✅ SUCCESS — Model responded:")
            print(f"  Resolved Model: {model_version}")
            print(f"  '{text}'")
    except HTTPError as e:
        body = e.read().decode()[:300]
        print(f"\n❌ FAILED — HTTP {e.code}")
        print(f"  Response: {body}")
        if e.code == 404:
            print(f"\n  💡 Model '{model}' not available. Try: gemini-2.5-flash, gemini-flash-latest")
        elif e.code == 429:
            print(f"\n  💡 Rate limited. Wait 60 seconds or check API enablement.")
    except URLError as e:
        print(f"\n❌ NETWORK ERROR: {e.reason}")


def test_gemini_openai_compat(api_key: str) -> None:
    """Test Gemini's OpenAI-compatible endpoint."""
    print(f"\n{'=' * 60}")
    print("TEST 3: Gemini — OpenAI-Compatible Endpoint")
    print("=" * 60)
    
    url = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
    
    payload = json.dumps({
        "model": "gemini-2.5-flash",
        "messages": [{"role": "user", "content": "Say hello in one sentence."}],
        "max_tokens": 50
    }).encode()
    
    try:
        req = Request(url, data=payload, headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}"
        })
        with urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode())
            text = data.get("choices", [{}])[0].get("message", {}).get("content", "")
            print(f"\n✅ SUCCESS — OpenAI-compat works!")
            print(f"  Model: {data.get('model', 'unknown')}")
            print(f"  Response: '{text}'")
            print(f"\n  💡 This means you can use Gemini as a DROP-IN replacement for DeepSeek!")
            print(f"     Just change baseURL to: https://generativelanguage.googleapis.com/v1beta/openai")
            print(f"     And use your GOOGLE_API_KEY as the bearer token.")
    except HTTPError as e:
        body = e.read().decode()[:300]
        print(f"\n❌ FAILED — HTTP {e.code}")
        print(f"  Response: {body}")
    except URLError as e:
        print(f"\n❌ NETWORK ERROR: {e.reason}")




def test_groq(api_key: str) -> None:
    """Test Groq connection and Llama 3 generation."""
    print(f"\n{'=' * 60}")
    print("TEST 5: Groq — Connection Test")
    print("=" * 60)
    
    url = "https://api.groq.com/openai/v1/chat/completions"
    
    payload = json.dumps({
        "model": "llama-3.1-8b-instant",
        "messages": [{"role": "user", "content": "Say hello in one sentence."}],
        "max_tokens": 50
    }).encode()
    
    try:
        req = Request(url, data=payload, headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "Gridlock-2/1.0"
        })
        with urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode())
            text = data.get("choices", [{}])[0].get("message", {}).get("content", "")
            print(f"\n✅ SUCCESS — Groq is working!")
            print(f"  Model: {data.get('model', 'unknown')}")
            print(f"  Response: '{text}'")
    except HTTPError as e:
        body = e.read().decode()[:300]
        print(f"\n❌ FAILED — HTTP {e.code}")
        print(f"  Response: {body}")
    except URLError as e:
        print(f"\n❌ NETWORK ERROR: {e.reason}")


def main() -> None:
    print("🔍 LLM Connection Test Script")
    print("=" * 60)
    
    keys = load_keys()
    
    google_key = keys.get("GOOGLE_API_KEY", "")
    groq_key = keys.get("GROQ_API_KEY", "")
    
    print(f"\nGoogle API Key: {'✅ Found (' + google_key[:8] + '...)' if google_key else '❌ Missing'}")
    print(f"Groq API Key: {'✅ Found (' + groq_key[:8] + '...)' if groq_key else '❌ Missing'}")
    
    if google_key:
        test_gemini_list_models(google_key)
        test_gemini_generate(google_key, "gemini-2.5-flash")
        test_gemini_generate(google_key, "gemini-flash-latest")
        test_gemini_openai_compat(google_key)
    
    if groq_key:
        test_groq(groq_key)
    
    print(f"\n{'=' * 60}")
    print("SUMMARY")
    print("=" * 60)
    print("\nIf Gemini List Models works but Generate fails with 429:")
    print("  → The API key is valid but the Generative Language API isn't enabled")
    print("  → Fix: https://console.cloud.google.com/apis/library/generativelanguage.googleapis.com")
    print("\nIf Gemini OpenAI-compat works:")
    print("  → Use it as a drop-in replacement for OpenAI SDK (same code, different URL)")
    print("\nIf everything fails:")
    print("  → Get a fresh key from https://aistudio.google.com/apikey → 'Create in new project'")


if __name__ == "__main__":
    main()
