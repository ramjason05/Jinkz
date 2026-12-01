import { Routes, Route } from 'react-router-dom';
import Sidebar from './components/Sidebar';
import Home from './pages/Home';
import Recc from './pages/Recc';
{/*
  Routes allows the different pages and route is the specific gateway
  */}


export default function App() {
  return (
    <>
      <Sidebar />
      <div className="main-content">
        <Routes>
          <Route path="/" element={<Home />} />
          <Route path="/recc" element={<Recc />} /> 
        </Routes>
      </div>
    </>
  )
}
