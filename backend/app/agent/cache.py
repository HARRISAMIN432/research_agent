import time
import hashlib
import json
from typing import Any, Optional, Dict, Tuple
from dataclasses import dataclass, field


@dataclass
class CacheEntry:
    value: Any
    timestamp: float = field(default_factory=time.time)
    ttl: int = 3600  # Default 1 hour TTL
    
    def is_expired(self) -> bool:
        return time.time() - self.timestamp > self.ttl


class Cache:
    """Simple in-memory cache with TTL support."""
    
    def __init__(self, max_size: int = 100, default_ttl: int = 3600):
        self._cache: Dict[str, CacheEntry] = {}
        self.max_size = max_size
        self.default_ttl = default_ttl
    
    def _get_key(self, *args, **kwargs) -> str:
        """Generate a cache key from arguments."""
        # Convert args to a stable string representation
        key_parts = []
        for arg in args:
            if isinstance(arg, (str, int, float, bool)):
                key_parts.append(str(arg))
            elif hasattr(arg, '__dict__'):
                # For objects, use a hash of their string representation
                key_parts.append(str(arg))
            else:
                key_parts.append(str(arg))
        
        # Add kwargs if present
        if kwargs:
            sorted_kwargs = sorted(kwargs.items())
            for k, v in sorted_kwargs:
                key_parts.append(f"{k}={v}")
        
        key_string = ":".join(key_parts)
        return hashlib.md5(key_string.encode()).hexdigest()
    
    def get(self, key: str) -> Optional[Any]:
        """Get a value from cache if it exists and hasn't expired."""
        entry = self._cache.get(key)
        if entry is None:
            return None
        if entry.is_expired():
            del self._cache[key]
            return None
        return entry.value
    
    def set(self, key: str, value: Any, ttl: int = None) -> None:
        """Store a value in cache."""
        # If cache is full, remove oldest entry
        if len(self._cache) >= self.max_size:
            oldest_key = min(self._cache.keys(), key=lambda k: self._cache[k].timestamp)
            del self._cache[oldest_key]
        
        ttl = ttl or self.default_ttl
        self._cache[key] = CacheEntry(value=value, ttl=ttl)
    
    def get_or_set(self, key: str, factory, ttl: int = None) -> Any:
        """Get from cache or compute and store."""
        value = self.get(key)
        if value is not None:
            return value
        
        # Compute the value
        value = factory()
        self.set(key, value, ttl)
        return value
    
    def clear(self) -> None:
        """Clear all cache entries."""
        self._cache.clear()
    
    def remove(self, key: str) -> None:
        """Remove a specific cache entry."""
        if key in self._cache:
            del self._cache[key]
    
    def size(self) -> int:
        """Return current number of cache entries."""
        return len(self._cache)


# Singleton instances for different caches
_report_cache = Cache(max_size=50, default_ttl=3600)  # 50 reports, 1 hour TTL
_kb_search_cache = Cache(max_size=100, default_ttl=3600)  # 100 KB searches, 1 hour TTL

def get_report_cache() -> Cache:
    """Get the report cache instance."""
    return _report_cache

def get_kb_search_cache() -> Cache:
    """Get the knowledge base search cache instance."""
    return _kb_search_cache