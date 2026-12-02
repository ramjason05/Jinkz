const API = import.meta.env.VITE_API_URL;
//javascript doesnt have a dotenv, but rather an import from ES module
// Promise = object that represents the eventual completetion/failure of a async

//async is the function that holds the await function for the API responsee
async function request(path, options) {
    const response = await fetch(`${API}${path}`, options); // combine a await + fetch to get response to API
    if (!response.ok) { // if failure to catch the response
        const err = await response.json().catch(() => ({})); // this gathers the details of the error
        //404 errors have string in detail : 422 validation errors 
        throw new Error(typeof err.detail =="string" ? err.detail : `Request failed (${response.status})`); //thorwing the error
    }
    return response.json(); 
}
//json helper function to pass in parameters of the API request
//FastAPI always needs these 3 parameters
const jsonPost = (body) => ({
    method: "POST", //method specified as post
    headers: {"Content-Type": "application/json"}, // headers specified that body is json
    body: JSON.stringify(body), // the data turned into text
});

//export = module to make it callable in other files
//arrow functions are good for funtions we are only going to use once: (parameters) => some code
//() if there are no parameters

//The call functions
//GET Function
export const searchSongs = (q, limit=20) =>
    request(`/songs?q=${encodeURIComponent(q)}&limit=${limit}`);
//POST function
export const buildProfile = (history) =>
    request("/profile", jsonPost({history}));
//Post Function
export const recommendSongs = (trackId, sessionId = null, topN = 10) => 
    request("/recommend", jsonPost({track_id: trackId, session_id: sessionId, top_n: topN}));
//GET function
export const getClusters = (maxPoints = 3000, clusterId = null)=> 
    request(`/clusters?max_points=${maxPoints}` + (clusterId !== null ? `&cluster_id=${clusterId}` : ""));

