import os
import django
import requests
import json
import assemblyai as aai
import yt_dlp

# Configure Django settings
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'ai_blog_app.settings')
django.setup()

from django.contrib.auth.models import User
from django.contrib.auth import authenticate, login, logout
from django.shortcuts import render, redirect
from django.contrib.auth.decorators import login_required
from django.views.decorators.csrf import csrf_exempt
from django.http import JsonResponse
from django.conf import settings
from .models import BlogPost


# Create your views here.
@login_required
def index(request):
    return render(request, 'index.html')


@csrf_exempt
def generate_blog(request):
    if request.method == 'POST':
        try:
            data = json.loads(request.body)
            yt_link = data['link']
        except (KeyError, json.JSONDecodeError):
            return JsonResponse({'error': 'Invalid JSON'}, status=400)

        # get yt title
        title = yt_title(yt_link)

        # get transcript
        transcription = get_transcription(yt_link)
        if not transcription:
            return JsonResponse({'error': 'No transcription'}, status=500)

        #save blog article to database
        new_blog_article = BlogPost.objects.create(
            user=request.user,
            youtube_title=title,
            youtube_url=yt_link,
            generated_content=transcription
        )
        new_blog_article.save()

        # Generate blog with multiple fallback options
        try:
            blog_content = generate_blog_with_ollama(transcription)
        except Exception as e:
            try:
                blog_content = generate_blog_with_huggingface(transcription)
            except Exception as e2:
                try:
                    blog_content = generate_blog_with_transformers(transcription)
                except Exception as e3:
                    # Final fallback - simple text processing
                    blog_content = generate_blog_simple_fallback(transcription)

        if not blog_content:
            return JsonResponse({'error': 'Failed to generate blog article'}, status=500)

        # return blog article as a response
        return JsonResponse({'content': blog_content})

    else:
        return JsonResponse({'error': 'No POST request'}, status=405)


def yt_title(link):
    ydl_opts = {
        'quiet': True,
        'no_warnings': True,
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        try:
            info = ydl.extract_info(link, download=False)
            return info.get('title', 'Unknown Title')
        except Exception as e:
            raise Exception(f"Failed to extract video info: {str(e)}")


def download_audio(link):
    output_path = settings.MEDIA_ROOT

    ydl_opts = {
        'format': 'bestaudio/best',
        'outtmpl': os.path.join(output_path, '%(title)s.%(ext)s'),
        'postprocessors': [{
            'key': 'FFmpegExtractAudio',
            'preferredcodec': 'mp3',
            'preferredquality': '192',
        }],
        'quiet': True,
        'no_warnings': True,
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        try:
            info = ydl.extract_info(link, download=True)
            title = info.get('title', 'audio')
            # Clean title for filename
            safe_title = "".join(c for c in title if c.isalnum() or c in (' ', '-', '_')).rstrip()
            audio_file = os.path.join(output_path, f"{safe_title}.mp3")
            return audio_file
        except Exception as e:
            raise Exception(f"Failed to download audio: {str(e)}")


def get_transcription(link):
    try:
        audio_file = download_audio(link)
        aai.settings.api_key = "your-token"

        transcriber = aai.Transcriber()
        transcript = transcriber.transcribe(audio_file)

        if os.path.exists(audio_file):
            os.remove(audio_file)
        return transcript.text
    except Exception as e:
        print(f"Transcription failed: {str(e)}")
        return None


def generate_blog_with_ollama(transcription):
    """
    Use Ollama (free local AI) - requires Ollama to be installed
    Download from: https://ollama.ai/
    """
    try:
        response = requests.post('http://localhost:11434/api/generate',
                                 json={
                                     'model': 'llama2',  # or 'mistral', 'codellama', etc.
                                     'prompt': f"""Convert this transcription into a well-structured blog post:

Transcription: {transcription}

Please create a blog post with:
- A compelling title
- Clear introduction
- Well-organized body paragraphs
- Conclusion
- Professional tone

Blog Post:""",
                                     'stream': False
                                 },
                                 timeout=60
                                 )

        if response.status_code == 200:
            return response.json()['response']
        else:
            raise Exception(f"Ollama API error: {response.status_code}")

    except requests.exceptions.ConnectionError:
        raise Exception("Ollama not running. Start with: ollama serve")
    except Exception as e:
        raise Exception(f"Ollama error: {str(e)}")


def generate_blog_with_huggingface(transcription):
    """
    Use Hugging Face Inference API (free tier available)
    """
    API_URL = "https://api-inference.huggingface.co/models/microsoft/DialoGPT-medium"

    # You can get a free API key from huggingface.co
    headers = {
        "Authorization": "Bearer YOUR_HUGGINGFACE_TOKEN_HERE"
    }

    payload = {
        "inputs": f"Convert this to a blog post: {transcription[:500]}...",  # Limit length
        "parameters": {
            "max_length": 500,
            "temperature": 0.7
        }
    }

    response = requests.post(API_URL, headers=headers, json=payload, timeout=30)

    if response.status_code == 200:
        result = response.json()
        if isinstance(result, list) and len(result) > 0:
            return result[0].get('generated_text', 'Generated content not available')
        return str(result)
    else:
        raise Exception(f"Hugging Face API error: {response.status_code}")


def generate_blog_with_transformers(transcription):
    """
    Use local transformers (requires installation)
    """
    try:
        from transformers import pipeline, set_seed

        # Use a smaller model for faster inference
        generator = pipeline('text-generation',
                             model='gpt2',  # Small, fast model
                             device=-1)  # Use CPU

        set_seed(42)

        prompt = f"""Transform this transcription into a professional blog post:

{transcription[:200]}...

Blog Post:
# """

        result = generator(prompt,
                           max_length=len(prompt.split()) + 200,
                           num_return_sequences=1,
                           temperature=0.7,
                           do_sample=True,
                           pad_token_id=50256)

        generated_text = result[0]['generated_text']
        blog_content = generated_text[len(prompt):].strip()

        return blog_content if blog_content else "Unable to generate blog content."

    except ImportError:
        raise Exception("Transformers library not installed. Install with: pip install transformers torch")
    except Exception as e:
        raise Exception(f"Transformers error: {str(e)}")


def generate_blog_simple_fallback(transcription):
    """
    Simple rule-based blog generation as final fallback
    """
    import re

    # Clean up transcription
    cleaned_text = re.sub(r'\s+', ' ', transcription.strip())

    # Split into sentences
    sentences = re.split(r'[.!?]+', cleaned_text)
    sentences = [s.strip() for s in sentences if s.strip()]

    if len(sentences) < 3:
        return f"""# Blog Post

## Introduction
{transcription}

## Summary
This content has been converted from transcription to blog format.

## Conclusion
Thank you for reading!"""

    # Generate title from first few words
    title_words = transcription.split()[:8]
    title = ' '.join(title_words).title()
    if not title.endswith(('.', '!', '?')):
        title = title.rstrip(',;:') + "..."

    # Create sections
    intro = sentences[0] if sentences else "Introduction content."
    body_sentences = sentences[1:-1] if len(sentences) > 2 else sentences[1:]
    conclusion = sentences[-1] if len(sentences) > 1 else "Thank you for reading."

    blog_post = f"""# {title}

## Introduction
{intro}

## Main Content
{' '.join(body_sentences)}

## Conclusion
{conclusion}

---
*This blog post was generated from transcription content.*"""

    return blog_post

def blog_list(request):
    blog_articles = BlogPost.objects.filter(user=request.user)
    return render(request, "blogs.html", {"blog_articles": blog_articles})

def blog_details(request, pk):
    blog_article_detail = BlogPost.objects.get(id=pk)
    if request.user == blog_article_detail.user:
        return render(request, 'blog-details.html', {"blog_article_detail": blog_article_detail})
    else:
        return redirect('/')
def user_login(request):
    if request.method == 'POST':
        username = request.POST['username']
        password = request.POST['password']

        user = authenticate(request, username=username, password=password)
        if user is not None:
            login(request, user)
            return redirect('/')
        else:
            error_message = "Invalid Username or Password"
            return render(request, 'login.html', {'error_message': error_message})

    return render(request, 'login.html')


def user_signup(request):
    if request.method == "POST":
        username = request.POST['username']
        email = request.POST['email']
        password = request.POST['password']
        repeatPassword = request.POST['repeatPassword']

        if password == repeatPassword:
            try:
                user = User.objects.create_user(username, email, password)
                user.save()
                login(request, user)
                return redirect('/')
            except:
                error_message = 'Error creating user'
                return render(request, 'signup.html', {'error_message': error_message})

        else:
            error_message = "Passwords don't match"
            return render(request, 'signup.html', {'error_message': error_message})
    return render(request, 'signup.html')


def user_logout(request):
    logout(request)
    return redirect('/')
