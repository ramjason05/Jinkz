const API = import.meta.env.VITE_API_URL;
//javascript doesnt have a dotenv, but rather an import

async function request(path, options) {
    const res = await fetch(`${API}${path}`, options);
    return await res.json;
    
}