import { useState} from "react";
import {Link} from "react-router-dom"
import {searchSongs, buildProfile, recommendSongs, getClusters } from "../api";


export default function Recc() {
    const [query, setQuery] = useState("R U Mine?");
    const [songs, setSongs] = useState([]); // shows the last search results
    const [sessionId, setSessionID] = useState(null);
    const [output,setOutput] = useState(""); // text shown in the box =

    async function test(label, call) {
        setOutput(`${label}...`);
        try {
            const data = await call();
            setOutput(`${label} Okay!\n\n` + JSON.stringify(data,null,2)) // 3 parameters, value = what turns in JSON string, replacer = filter, space = indent each level(2 indents)
            return data;
        } catch (err) {
                setOutput(`${label} FAILED \n\n${err.message}`);
            }
        }
    
    const testSongs = async () => {
        const data = await test(" GET /songs", () => searchSongs(query, 5));
        if (data) setSongs(data); //appends the songs searched to the songs [] array
    }
    const testProfile = async() => {
        const ids = songs.map((s) => s.track_id); // maps every song with their track_id
        const data = await test("POST /profile", () => buildProfile(ids))
    }
    const testRecc= () => 
        test("POST /recommend", () => recommendSongs(songs[0].track_id, sessionId, 5));
    const testClusters = () => test("GET /clusters", () => getClusters(100));

    return (
        <div className="container  text">
            <h1 className="logo"> Musik-Recc</h1>

            <input value ={query} onChange={(e) => setQuery(e.target.value)} />
            <div>
                <button onClick ={testSongs}> Search! </button>
                <button onClick ={testProfile} disabled={songs.length === 0}> Make Your Profile! </button> 
                <button onClick ={testRecc} disabled = {songs.length === 0}> Reccomend! </button>
                <button onClick ={testClusters}> Test Your Clusters! </button>
            </div>
            <p> songs loaded: {songs.length} | session: {sessionId ??"none"}</p>
            <pre style ={{textAlign:"left", overflow:"auto", maxHeight: "60vh"}}>{output} </pre> 
        </div>
    );
    //JS has two equality checkers,== checks and converts type if wrong, EX: (0 == "0") True 
    //=== is strict and doesn't compare values and types EX : (0=== "0") False
}
