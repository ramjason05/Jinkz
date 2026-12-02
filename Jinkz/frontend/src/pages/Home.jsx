{/*
   useNavigate = allows you to change routes progmatically with navigate('/recc)
    
    */}

import {useNavigate} from 'react-router-dom'

export default function Home() {
    const navigate = useNavigate(); 
    return (
        <>
        <div className="container anim">
          <h1 className="logo">Welcome to Jinkz!!!</h1>
          <span className="text">
            The One in all music application, your local radios, your local music, your local vibes
          </span>
        </div>

        <div className="main-box-border">
            <img src="/photos/purple-record.png" className="img-border" alt="record-img" id="record"/>
        </div>

        <div className="Music-Disco container">
            <h3 className="text">Find your Local Bands Here</h3>
            <span className="text">Find what Fits You </span>
        </div>
        <div className ="grid anim">
            <img className="anim" src="/photos/img2.png"></img>
            <img className="anim" src="/photos/img3.png"></img>
        </div>
        <div className="grid anim">
        </div>
        
        </>
    )
}