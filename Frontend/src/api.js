const apiBaseUrl = (import.meta.env.VITE_API_URL || '').replace(/\/+$/, '');

if (import.meta.env.PROD && !apiBaseUrl) {
  throw new Error('VITE_API_URL must be set to the backend origin for production builds.');
}

export function configureApiBaseUrl() {
  if (!apiBaseUrl) return;

  const nativeFetch = window.fetch.bind(window);
  window.fetch = (input, init) => {
    if (typeof input === 'string' && (input === '/health' || input.startsWith('/api/'))) {
      return nativeFetch(`${apiBaseUrl}${input}`, init);
    }
    return nativeFetch(input, init);
  };
}
