const ws = new WebSocket(`ws://${location.host}/ws`);

// DOM references
const elState = document.getElementById('fsw-state');
const elAlt = document.getElementById('val-alt');
const elVz = document.getElementById('val-vz');
const elFuel = document.getElementById('val-fuel');
const elThrot = document.getElementById('val-throttle');

let telem = { alt: 0, vz: 0, fuel: 0, throttle: 0, pitch: 0, state: "AWAITING DATALINK..." };

ws.onopen = () => { elState.textContent = "DATALINK ESTABLISHED"; elState.style.color = "#00f0ff"; };
ws.onclose = () => { elState.textContent = "SIGNAL LOST"; elState.style.color = "#ff3366"; };
ws.onmessage = (e) => {
    try {
        const data = JSON.parse(e.data);
        telem = { ...telem, ...data };
        if(data.state) elState.textContent = data.state;
        if(data.alt !== undefined) elAlt.textContent = (data.alt / 1000).toFixed(2);
        if(data.vz !== undefined) elVz.textContent = data.vz.toFixed(1);
        if(data.fuel !== undefined) elFuel.textContent = data.fuel.toFixed(0);
        if(data.throttle !== undefined) elThrot.textContent = (Math.max(data.throttle, 0) * 100).toFixed(0);
    } catch(err) {}
};

// Button Hooks for Bidirectional FSW
document.getElementById('btn-jettison').onclick = () => {
    ws.send(JSON.stringify({action: "JETTISON"}));
    document.getElementById('cmd-ack').innerText = ">> TX_UPLOAD: JETTISON STG 1";
};
let rcsFiredTime = 0;
document.getElementById('btn-rcs').onclick = () => {
    ws.send(JSON.stringify({action: "RCS_PITCH"}));
    document.getElementById('cmd-ack').innerText = ">> TX_UPLOAD: RCS BURST CMD";
    rcsFiredTime = Date.now(); // trigger visual
};
window.setWarp = function(mult) {
    ws.send(JSON.stringify({action: "TIME_WARP", multiplier: mult}));
    document.getElementById('cmd-ack').innerText = ">> TX_UPLOAD: WARP " + mult + "X";
};


// ----------------------------------------------------
// TRUE 3D SIMULATION (THREE.JS)
// ----------------------------------------------------
const container = document.querySelector('.canvas-wrapper');
container.innerHTML = ''; 

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x02040a); 
scene.fog = new THREE.FogExp2(0x02040a, 0.0005);

const camera = new THREE.PerspectiveCamera(45, container.clientWidth / container.clientHeight, 0.1, 5000000000);
camera.position.set(0, 15, 60);

const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, logarithmicDepthBuffer: true }); // Logarithmic depth allows vast solar system scaling without z-fighting
renderer.setSize(container.clientWidth, container.clientHeight);
renderer.setPixelRatio(window.devicePixelRatio);
container.appendChild(renderer.domElement);

window.addEventListener('resize', () => {
    renderer.setSize(container.clientWidth, container.clientHeight);
    camera.aspect = container.clientWidth / container.clientHeight;
    camera.updateProjectionMatrix();
});

// Lighting
const ambientLight = new THREE.AmbientLight(0x404040, 2.0);
scene.add(ambientLight);
const dirLight = new THREE.DirectionalLight(0xffffff, 2.5);
dirLight.position.set(10000, 10000, 50000);
scene.add(dirLight);

// ---------------- BUILD ROCKET ----------------
const rocketGroup = new THREE.Group();

const hullMat = new THREE.MeshStandardMaterial({ color: 0xcccccc, metalness: 0.8, roughness: 0.2 });
const body = new THREE.Mesh(new THREE.CylinderGeometry(1.5, 1.5, 15, 32), hullMat);
body.position.y = 7.5;
rocketGroup.add(body);

const nose = new THREE.Mesh(new THREE.ConeGeometry(1.5, 4, 32), hullMat);
nose.position.y = 17; 
rocketGroup.add(nose);

for (let i = 0; i < 4; i++) {
    const fin = new THREE.Mesh(new THREE.BoxGeometry(0.2, 3, 3), hullMat);
    fin.position.y = 1.5;
    fin.position.x = Math.sin((i / 4) * Math.PI * 2) * 2.5;
    fin.position.z = Math.cos((i / 4) * Math.PI * 2) * 2.5;
    fin.rotation.y = -(i / 4) * Math.PI * 2;
    rocketGroup.add(fin);
}

const nozzle = new THREE.Mesh(new THREE.CylinderGeometry(1.0, 1.4, 2, 16), new THREE.MeshStandardMaterial({ color: 0x333333 }));
nozzle.position.y = -1;
rocketGroup.add(nozzle);

const engineLight = new THREE.PointLight(0xff9900, 0, 150);
engineLight.position.set(0, -5, 0);
rocketGroup.add(engineLight);

scene.add(rocketGroup);

const canvasTex = document.createElement('canvas');
canvasTex.width = 64; canvasTex.height = 64;
const ctxTex = canvasTex.getContext('2d');
ctxTex.beginPath(); ctxTex.arc(32, 32, 28, 0, Math.PI*2); 
ctxTex.fillStyle = '#ffffff'; 
ctxTex.shadowBlur = 10; ctxTex.shadowColor = '#00f0ff';
ctxTex.fill();
const circleTex = new THREE.CanvasTexture(canvasTex);

const dotMat = new THREE.SpriteMaterial({ map: circleTex, color: 0x00f0ff, transparent: true, blending: THREE.AdditiveBlending });
const rocketDot = new THREE.Sprite(dotMat);
rocketDot.scale.set(2500, 2500, 1); // Large visible glowing sphere in macroscopic scale
rocketDot.visible = false;
scene.add(rocketDot);

// ---------------- TRAJECTORY ARC TRAIL ----------------
const MAX_TRAIL_POINTS = 2000;
const trailPositions = new Float32Array(MAX_TRAIL_POINTS * 3);
const trailGeo = new THREE.BufferGeometry();
trailGeo.setAttribute('position', new THREE.BufferAttribute(trailPositions, 3));
trailGeo.setDrawRange(0, 0); // Start empty
const trailMat = new THREE.LineBasicMaterial({
    color: 0xffd700, // NASA golden trajectory color
    transparent: true,
    opacity: 0.85,
    blending: THREE.AdditiveBlending,
    linewidth: 2 // Note: WebGL only respects linewidth on some platforms
});
const trajectoryTrail = new THREE.Line(trailGeo, trailMat);
trajectoryTrail.visible = false;
scene.add(trajectoryTrail);

let trailHead = 0;      // Current write index
let trailCount = 0;     // How many points recorded so far
let lastTrailPos = null; // Last recorded position (avoid duplicates)

// ---------------- ENVIRONMENT & PLANETS ----------------
const starGeo = new THREE.BufferGeometry();
const starCount = 10000;
const starPos = new Float32Array(starCount * 3);
for(let i=0; i<starCount*3; i++) {
    starPos[i] = (Math.random() - 0.5) * 5000000; // Wrap the entire solar system mapping
}
starGeo.setAttribute('position', new THREE.BufferAttribute(starPos, 3));
const starField = new THREE.Points(starGeo, new THREE.PointsMaterial({ color: 0xffffff, size: 2.0, transparent: true, opacity: 0 }));
scene.add(starField);

const gridHelper = new THREE.GridHelper(5000, 200, 0x00f0ff, 0x112233);
scene.add(gridHelper);

// Earth (Massive scale)
const earthGeo = new THREE.SphereGeometry(6371, 64, 64);
const earthMat = new THREE.MeshStandardMaterial({ color: 0x1b4b8a, roughness: 1.0 });
const earthMesh = new THREE.Mesh(earthGeo, earthMat);
earthMesh.position.set(0, -6371, 0); // Ground sits exactly at y=0!
scene.add(earthMesh);

// Celestrak Satellite Conjunction Mesh (Starlink/Debris)
const satGeo = new THREE.BufferGeometry();
const satCount = 250;
const satPos = new Float32Array(satCount * 3);
for(let i=0; i<satCount; i++) {
    // Random orbit around Earth mesh radius
    let r = 6371 + 400 + Math.random() * 800; // 400-1200km altitude
    let theta = Math.random() * Math.PI * 2;
    let phi = Math.random() * Math.PI;
    satPos[i*3]   = r * Math.sin(phi) * Math.cos(theta);
    satPos[i*3+1] = r * Math.cos(phi); // Local center of geometry
    satPos[i*3+2] = r * Math.sin(phi) * Math.sin(theta);
}
satGeo.setAttribute('position', new THREE.BufferAttribute(satPos, 3));
const satMat = new THREE.PointsMaterial({ color: 0xff33cc, size: 250.0, transparent: true, blending: THREE.AdditiveBlending });
const satSystem = new THREE.Points(satGeo, satMat);
satSystem.position.copy(earthMesh.position); // Align coordinate pivot to Earth Core
satSystem.visible = false;
scene.add(satSystem);

// Moon
const moonMesh = new THREE.Mesh(new THREE.SphereGeometry(1737, 32, 32), new THREE.MeshStandardMaterial({ color: 0x888888, roughness: 1.0 }));
moonMesh.position.set(50000, 15000, -50000); // Scaled for visual immersion
scene.add(moonMesh);

// Mars
const marsMesh = new THREE.Mesh(new THREE.SphereGeometry(3389, 32, 32), new THREE.MeshStandardMaterial({ color: 0xcc3300, roughness: 0.8 }));
marsMesh.position.set(-80000, 20000, -70000); // 
scene.add(marsMesh);

// ---------------- PARTICLES (ENGINE + RCS) ----------------
const particleCount = 300;
const pGeo = new THREE.BufferGeometry();
const pp = new Float32Array(particleCount * 3);
const pv = []; 
for(let i=0; i<particleCount*3; i++) pp[i] = 0;
pGeo.setAttribute('position', new THREE.BufferAttribute(pp, 3));
const pMat = new THREE.PointsMaterial({ color: 0xff6600, size: 2.5, transparent: true, opacity: 0.8, blending: THREE.AdditiveBlending });
const particleSystem = new THREE.Points(pGeo, pMat);
scene.add(particleSystem);

// RCS Particles (White Gas)
const rcsGeo = new THREE.BufferGeometry();
const rcsP = new Float32Array(100 * 3);
const rcsV = [];
for(let i=0; i<300; i++) rcsP[i] = 0;
rcsGeo.setAttribute('position', new THREE.BufferAttribute(rcsP, 3));
const rcsMat = new THREE.PointsMaterial({ color: 0xffffff, size: 4.0, transparent: true, opacity: 0.8, blending: THREE.AdditiveBlending });
const rcsSystem = new THREE.Points(rcsGeo, rcsMat);
scene.add(rcsSystem);


let pIndex = 0;
let rcsIndex = 0;

function animateParticles(throttle, vz) {
    const pos = particleSystem.geometry.attributes.position.array;
    if (throttle > 0 && telem.alt >= 0.0) {
        let spawnLimit = Math.floor(throttle * 8);
        for(let i=0; i<spawnLimit; i++) {
            let rVec = new THREE.Vector3();
            nozzle.getWorldPosition(rVec);
            pIndex = (pIndex + 1) % particleCount;
            let offset = pIndex * 3;
            pos[offset] = rVec.x + (Math.random() - 0.5) * 1.5;
            pos[offset+1] = rVec.y - 1;
            pos[offset+2] = rVec.z + (Math.random() - 0.5) * 1.5;
            pv[pIndex] = { vx: (Math.random() - 0.5), vy: (Math.random() * -1) - vz*0.05 - 1.0, vz: (Math.random() - 0.5) };
        }
    }
    for(let i=0; i<particleCount; i++) {
        if(pv[i]) {
            pos[i*3] += pv[i].vx; pos[i*3+1] += pv[i].vy; pos[i*3+2] += pv[i].vz;
            if (pos[i*3+1] < -100 || pos[i*3+1] < earthMesh.position.y) pv[i] = null;
        } else {
            pos[i*3+1] = -1000;
        }
    }
    particleSystem.geometry.attributes.position.needsUpdate = true;
    
    // RCS Animation
    const rpos = rcsSystem.geometry.attributes.position.array;
    if (Date.now() - rcsFiredTime < 300) {
        for(let j=0; j<5; j++) {
            let noseVec = new THREE.Vector3();
            nose.getWorldPosition(noseVec);
            rcsIndex = (rcsIndex + 1) % 100;
            let offset = rcsIndex * 3;
            rpos[offset] = noseVec.x; rpos[offset+1] = noseVec.y; rpos[offset+2] = noseVec.z;
            rcsV[rcsIndex] = { vx: -3.0 - Math.random(), vy: Math.random() - 0.5, vz: Math.random() - 0.5 };
        }
    }
    for(let i=0; i<100; i++) {
        if(rcsV[i]) {
            rpos[i*3] += rcsV[i].vx; rpos[i*3+1] += rcsV[i].vy; rpos[i*3+2] += rcsV[i].vz;
            if (Date.now() - rcsFiredTime > 1000) rcsV[i] = null; // fade out life
        } else { rpos[i*3+1] = -10000; }
    }
    rcsSystem.geometry.attributes.position.needsUpdate = true;
}

// ---------------- RENDER LOOP ----------------
function projectLabel(mesh, elementId, yOffset) {
    let vector = new THREE.Vector3();
    mesh.getWorldPosition(vector);
    vector.y += yOffset;
    vector.project(camera);
    let el = document.getElementById(elementId);
    if (!el) return;
    if (vector.z > 1.0 || vector.z < -1.0) {
        el.style.display = 'none';
    } else {
        el.style.display = 'block';
        let screenX = (vector.x * 0.5 + 0.5) * container.clientWidth;
        let screenY = (-(vector.y * 0.5) + 0.5) * container.clientHeight;
        el.style.left = screenX + 'px';
        el.style.top = screenY + 'px';
    }
}

function animate() {
    requestAnimationFrame(animate);
    
    let drawAlt = telem.alt; 
    let isDeepSpace = telem.alt > 112000; // Trigger vast camera zoom at Escape/Orbital heights !
    
    let altNormalized = Math.min(Math.max(drawAlt / 85000.0, 0), 1); // Phase by Karman line 85km
    
    // Atmospheric HUD Logging
    let atmoPhase = "TROPOSPHERE";
    if (drawAlt > 12000) atmoPhase = "STRATOSPHERE";
    if (drawAlt > 50000) atmoPhase = "MESOSPHERE (MAX Q)";
    if (drawAlt > 85000) atmoPhase = "THERMOSPHERE / KARMAN LINE";
    if (isDeepSpace) atmoPhase = "DEEP SPACE";

    let skyR = Math.floor(135 * (1 - altNormalized));
    let skyG = Math.floor(206 * (1 - altNormalized));
    let skyB = Math.floor(235 * (1 - altNormalized)); 
    
    if (altNormalized > 0.9) {
        scene.background.setHex(0x02040a);
        scene.fog.color.setHex(0x02040a);
    } else {
        let col = `rgb(${skyR},${skyG},${skyB})`;
        scene.background.setStyle(col);
        scene.fog.color.setStyle(col);
    }
    
    starField.material.opacity = Math.max((altNormalized - 0.1) * 1.5, 0);

    // Orbital wrapping algorithms (Translate flat-tangent physics to spherical graphics)
    // Earth mesh radius is ~9000 visual units. orbit ring should be just outside that.
    let earthVisualRadius = 9000;
    let orbitRingRadius = earthVisualRadius + Math.min((drawAlt / 1000) * 0.5, 3000); // max 3000 units above surface
    let theta = (telem.pos_x || 0) / 6371000; // angle around Earth in radians
    let visual_r = orbitRingRadius;
    
    let orbitX = visual_r * Math.sin(theta);
    let orbitY = earthMesh.position.y + visual_r * Math.cos(theta);
    
    // Position updates
    rocketGroup.position.y = Math.max(0, drawAlt * 0.05); // local height scale
    rocketGroup.rotation.z = -telem.pitch; // Gravity Bank
    
    // Map horizontal physics position to visual X axis in local space
    if (!isDeepSpace) {
        rocketGroup.position.x = (telem.pos_x || 0) * 0.05;
        // Infinite scrolling grid illusion (Cell size = 5000/200 = 25)
        gridHelper.position.x = Math.floor(rocketGroup.position.x / 25) * 25;
    }
    
    // Automatic Cold-Gas RCS Visualization
    if (!window.lastPitch) window.lastPitch = telem.pitch;
    let pitchDelta = Math.abs(telem.pitch - window.lastPitch);
    if ((pitchDelta > 0.005 && drawAlt > 35000) || (drawAlt < 80000 && telem.pitch >= 1.24 && drawAlt > 20000)) { 
        // Automatically fire RCS when aggressively pitching or when Auto-Stabilizer is holding Cap
        rcsFiredTime = Date.now();
    }
    window.lastPitch = telem.pitch;
    
    // Solar System Zoom-out Logic
    if (isDeepSpace && !rocketDot.visible) {
        rocketDot.visible = true;
        satSystem.visible = true; // Reveal the conjunction network
        scene.fog.density = 0; // remove local fog
        // Switch representation from full 3D rocket to pulsating dot
        rocketGroup.visible = false;
        particleSystem.visible = false;
        rcsSystem.visible = false; // Prevents the RCS from rendering in global space
        gridHelper.visible = false; // Hide the runway grid!
        
        // *** INSTANT CAMERA SNAP on first entry — prevents dot sweeping in from screen edge ***
        let snap_dist = 9000 * 2.8;
        camera.position.set(0, earthMesh.position.y, snap_dist);
        camera.lookAt(earthMesh.position);
    }
    
    if (isDeepSpace) {
        // Show trail on first entry, reset history
        if (!trajectoryTrail.visible) {
            trajectoryTrail.visible = true;
            trailHead = 0; trailCount = 0; lastTrailPos = null;
            trailGeo.setDrawRange(0, 0);
        }
        // Macroscopic zoom out!
        let targetDotPos = new THREE.Vector3(orbitX, orbitY, 0);
        
        // Interplanetary Slingshot Visualization
        if (telem.state === "TRANS_MARTIAN_INJECTION") {
            // Lerp from current orbit position toward Mars
            let lerpT = Math.min(1.0, Math.max(0, (telem.pos_x || 0) / 200000000.0));
            targetDotPos.lerpVectors(new THREE.Vector3(orbitX, orbitY, 0), marsMesh.position, lerpT);
            
            // Pan camera to smoothly expand the field of view between Earth and Mars
            let camLook = new THREE.Vector3().lerpVectors(earthMesh.position, marsMesh.position, lerpT * 0.5);
            camera.lookAt(camLook);
        } else {
            camera.lookAt(earthMesh.position);
        }
        
        rocketDot.position.copy(targetDotPos); // Revolve around planet or slingshot!
        
        // --- Record trail every 3 frames, no threshold ---
        if (!window._tf) window._tf = 0;
        if (++window._tf >= 3) {
            window._tf = 0;
            let px = targetDotPos.x, py = targetDotPos.y, pz = targetDotPos.z;
            trailPositions[trailHead * 3]     = px;
            trailPositions[trailHead * 3 + 1] = py;
            trailPositions[trailHead * 3 + 2] = pz;
            trailHead = (trailHead + 1) % MAX_TRAIL_POINTS;
            trailCount = Math.min(trailCount + 1, MAX_TRAIL_POINTS);
            trailGeo.attributes.position.needsUpdate = true;
            trailGeo.setDrawRange(0, trailCount);
        }
        
        // Pulsate dot
        const pulse = (Math.sin(Date.now() * 0.005) + 1.0) * 0.5;
        rocketDot.material.opacity = 0.5 + 0.5 * pulse;
        
        // Reveal the labels
        document.getElementById('planet-labels').style.opacity = 1;
        projectLabel(earthMesh, 'label-earth', 9000);
        projectLabel(moonMesh, 'label-moon', 3000);
        projectLabel(marsMesh, 'label-mars', 5000);
        
        // Earth Rotation & Celestrak Swarm Dynamics (Cosmic scale mapping)
        earthMesh.rotation.y += 0.0005;
        satSystem.rotation.y -= 0.002;
        satSystem.rotation.z += 0.0005;
        
        // Adjust camera to look between Earth and Mars to capture the journey
        if (telem.state === "TRANS_MARTIAN_INJECTION") {
            let camLook = new THREE.Vector3().lerpVectors(earthMesh.position, marsMesh.position, 0.5);
            camera.position.x += (camLook.x - camera.position.x) * 0.02;
            camera.position.y += (camLook.y + 20000 - camera.position.y) * 0.02;
            camera.position.z += (100000 - camera.position.z) * 0.02;
            camera.lookAt(camLook);
        } else {
            // Fixed camera distance — close enough to see Earth + orbit ring clearly
            let required_dist = earthVisualRadius * 2.8; // ~25,200 — always fits the orbit ring
            camera.position.x += (0 - camera.position.x) * 0.05;
            camera.position.y += (earthMesh.position.y - camera.position.y) * 0.05;
            camera.position.z += (required_dist - camera.position.z) * 0.05;
            camera.lookAt(earthMesh.position);
        }
        
    } else {
        document.getElementById('planet-labels').style.opacity = 0;
        
        // Hide & reset trail when back in local atmospheric mode
        if (trajectoryTrail.visible) {
            trajectoryTrail.visible = false;
            trailHead = 0; trailCount = 0; lastTrailPos = null;
            trailGeo.setDrawRange(0, 0);
        }
        
        // Roll Earth perfectly with ground travel equivalent
        earthMesh.rotation.z = -theta;
        
        // Dynamic Panning Chase Camera (Following the horizontally flying rocket)
        let targetCamX = rocketGroup.position.x + Math.sin(telem.pitch) * -40; // Pan camera opposite to pitch direction
        
        // Smooth lerping
        camera.position.x += (targetCamX - camera.position.x) * 0.05;
        camera.position.y = rocketGroup.position.y + 15;
        camera.position.z = 60 + Math.min(drawAlt * 0.001, 80); 
        
        // Cinematic Engine Shake
        let shake = (telem.throttle > 0) ? (Math.random() - 0.5) * 0.5 : 0;
        camera.position.x += shake;
        camera.position.y += shake;
        
        camera.lookAt(rocketGroup.position);
    }

    let t = Math.max(telem.throttle, 0);
    engineLight.intensity = t * 5; 
    animateParticles(t, telem.vz);
    
    // 5. Floating 3D HUD tracking
    const hud = document.getElementById('floating-hud');
    if (isDeepSpace) {
        hud.style.opacity = 0;
    } else {
        hud.style.opacity = 1;
        // Project 3D rocket position to 2D screen coordinates
        let vector = new THREE.Vector3();
        rocketGroup.getWorldPosition(vector);
        vector.y += 5; // Offset slightly above
        vector.project(camera);
        
        let screenX = (vector.x * 0.5 + 0.5) * container.clientWidth;
        let screenY = (-(vector.y * 0.5) + 0.5) * container.clientHeight;
        
        hud.style.left = (screenX + 30) + 'px';
        hud.style.top = (screenY - 20) + 'px';
        
        document.getElementById('hud-pitch').innerHTML = `PITCH: ${(telem.pitch * (180/Math.PI)).toFixed(1)}&deg;`;
        document.getElementById('hud-throt').innerText = `THRUST: ${(t*100).toFixed(1)}%`;
        document.getElementById('hud-mass').innerText = `MASS: ${telem.fuel.toFixed(0)} KG`;
    }

    // Dashboard Output
    let logs = [`> FSW_INIT: PRIMARY TURBOPUMP NOMINAL`, `> ENVIRONMENT: ${atmoPhase}`];
    if (telem.pitch > 0.1 &&!isDeepSpace) logs.push(`> GNC: GRAVITY TURN PITCH EXECUTING`);
    if (telem.alt < 80000 && telem.pitch >= 0.34 && !isDeepSpace) {
        logs.push(`> RCS: ACTIVE AUTO-STABILIZER (PROGRADE CLAMP)`);
    } else if (rcsFiredTime > 0) {
        logs.push(`> RCS: COLD GAS ATTITUDE JET FIRED`);
    }
    
    if (telem.alt > 100000) {
        logs.push(`> SENSOR: EXTERNAL PRESSURE 0 kPa. VACUUM ACHIEVED.`);
        logs.push(`> NAV TARGET: MARS (NASA JPL HORIZONS)`);
        logs.push(`> OPTIMAL FLIGHT TIME: 236 DAYS`);
        logs.push(`> PAYLOAD RESERVE CAPACITY: +2,400 KG`);
    }

    const logDiv = document.getElementById('mission-log');
    if (logDiv) {
        logDiv.innerHTML = logs.map((msg, i) => 
            `<div style="opacity: ${0.4 + (i/logs.length)*0.6}; padding: 2px 0;">${msg}</div>`
        ).join('');
    }
    
    renderer.render(scene, camera);
}
animate();
