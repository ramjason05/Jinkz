import {useState} from "react"; {/* setting variables in jsx, [something, setSomething] = useState(initialValue) */}
import {Link} from "react-router-dom";

{/* Side Bar content,icon, and where it leads to */}
const navItems = [
    { to: "/", icon: "bx bx-home", label: "Home"},
    { to: "/listen", icon: "bx bx-play-circle", label: "Listen"},
    { to: "/recc", icon: "bx bx-music", label: "Musik-Recc"},
    { to: "/local-finder", icon: "bx bx-map", label: "Local-Finder"},
    {to: "/new", icon: "bx bx-news", label: "Newest Releases"},
]
{/*
export means other files can import this function
File's main export, the default one if not specified
function is defining its a function
 */}
 {/* ? is a conditional = condition(bool) ? value if true: value if false */}

 {/* Link is like anchor tag with href=, but instead uses to= for the react-router-dom */}
export default function Sidebar() {
    const [open, setOpen] = useState(false); {/* variable = open, and setOpen will be the function to open it */}
    return (
       <div className={`sidebar ${open ? "active" : "" }`}> {/* if open is true, add active class, else nothing */}
        <div className="top">
            <i className="bx bx-menu" id="btn" onClick={() => setOpen(!open)}></i> {/* onClick will set open(right now false) to opposite */}
        </div>
        <ul>
            {navItems.map((item) => (
                <li key={item.to}>
                    <Link to={item.to}>  
                        <i className={`bx ${item.icon}`}></i> {/* i for icon */}
                    </Link>
                    <span className="tooltip">{item.label}</span>
                </li>
            ))}
        </ul>
        </div>
    )
}