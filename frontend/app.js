const API = "https:http://127.0.0.1:8000"

async function searchSongs(query) {
    const res = await fetch(` ${API}/songs?q=${encodeURIComponent(query)}&limit=10`)
    return await res.json()
};