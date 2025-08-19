from django.shortcuts import render
from .bm25_search import search  # your BM25 search code

def search_view(request):
    query = request.GET.get('q', '')
    results = []
    if query:
        results = search(query)
    return render(request, 'search_app/search.html', {'results': results, 'query': query})
    
