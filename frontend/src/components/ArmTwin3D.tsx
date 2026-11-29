import { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { STLLoader } from 'three/addons/loaders/STLLoader.js';
import URDFLoader, { type URDFJoint, type URDFRobot } from 'urdf-loader';
import type { RobotSnapshot, WorldFace } from '../types';

interface Props {
  snapshot: RobotSnapshot | null;
  urdfUrl: string;
  planPath: number[][];
}

const GRIPPER_JOINT = 'rev_motor_08';
const MAX_FACES = 4;
const MIN_CONF = 0.5;
const FACE_FADE_SEC = 1.0;

interface FaceSlotVisual {
  group: THREE.Group;
  headMat: THREE.MeshStandardMaterial;
  eyeMat: THREE.MeshBasicMaterial;
  wireMat: THREE.LineBasicMaterial;
  dropLine: THREE.Line;
  dropMat: THREE.LineBasicMaterial;
  floorRing: THREE.Mesh;
  floorMat: THREE.MeshBasicMaterial;
  smoothPos: THREE.Vector3;
  initialized: boolean;
}

export function ArmTwin3D({ snapshot, urdfUrl, planPath }: Props) {
  const hostRef = useRef<HTMLDivElement>(null);
  const robotRef = useRef<URDFRobot | null>(null);
  const trailPtsRef = useRef<THREE.Vector3[]>([]);
  const trailLineRef = useRef<THREE.Line | null>(null);
  const planLineRef = useRef<THREE.Line | null>(null);
  const snapshotRef = useRef<RobotSnapshot | null>(snapshot);
  snapshotRef.current = snapshot;
  const [loadedPct, setLoadedPct] = useState(0);
  const [loadErr, setLoadErr] = useState<string | null>(null);

  useEffect(() => {
    const host = hostRef.current;
    if (!host) return;

    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false, powerPreference: 'high-performance' });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setClearColor(0xffffff, 1);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.06;
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    host.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0xffffff);

    const camera = new THREE.PerspectiveCamera(34, 1, 0.02, 25);
    camera.position.set(1.06, 0.72, 1.16);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.target.set(0.02, 0.22, 0.16);
    controls.minDistance = 0.3;
    controls.maxDistance = 5.2;
    controls.maxPolarAngle = Math.PI * 0.49;

    scene.add(new THREE.HemisphereLight(0xffffff, 0xd9d9d9, 1.15));

    const key = new THREE.DirectionalLight(0xffffff, 1.55);
    key.position.set(1.6, 2.8, 1.4);
    key.castShadow = true;
    key.shadow.mapSize.set(1024, 1024);
    key.shadow.bias = -0.0005;
    scene.add(key);

    const fill = new THREE.DirectionalLight(0xffffff, 0.55);
    fill.position.set(-1.6, 1.1, -1.2);
    scene.add(fill);

    const floor = new THREE.Mesh(
      new THREE.CircleGeometry(3.2, 72),
      new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.96, metalness: 0.0 }),
    );
    floor.rotation.x = -Math.PI / 2;
    floor.receiveShadow = true;
    scene.add(floor);

    const grid = new THREE.GridHelper(3.4, 34, 0xe5e5e5, 0xf2f2f2);
    grid.position.y = 0.001;
    scene.add(grid);

    const world = new THREE.Group();
    world.rotation.x = -Math.PI / 2;
    scene.add(world);

    // Desk outline (+Y side)
    const deskBorder = new THREE.LineSegments(
      new THREE.EdgesGeometry(new THREE.BoxGeometry(0.92, 0.58, 0.012)),
      new THREE.LineBasicMaterial({ color: 0x000000, transparent: true, opacity: 0.22 }),
    );
    deskBorder.position.set(0, 0.24, -0.006);
    world.add(deskBorder);

    // Range arcs behind the table (-Y)
    for (const [radius, opacity] of [
      [0.65, 0.22],
      [1.25, 0.14],
    ] as const) {
      const arc = new THREE.Mesh(
        new THREE.RingGeometry(radius, radius + 0.003, 64, 1, -Math.PI * 0.9, Math.PI * 0.8),
        new THREE.MeshBasicMaterial({ color: 0x000000, side: THREE.DoubleSide, transparent: true, opacity }),
      );
      arc.position.z = 0.002;
      world.add(arc);
    }

    const trailLine = new THREE.Line(
      new THREE.BufferGeometry(),
      new THREE.LineBasicMaterial({ color: 0x777777, transparent: true, opacity: 0.45 }),
    );
    world.add(trailLine);
    trailLineRef.current = trailLine;

    const planLine = new THREE.Line(
      new THREE.BufferGeometry(),
      new THREE.LineBasicMaterial({ color: 0x000000, transparent: true, opacity: 0.85 }),
    );
    world.add(planLine);
    planLineRef.current = planLine;

    const camSightGeo = new THREE.BufferGeometry();
    const camSightLine = new THREE.Line(
      camSightGeo,
      new THREE.LineBasicMaterial({ color: 0x999999, transparent: true, opacity: 0.35 }),
    );
    camSightLine.visible = false;
    world.add(camSightLine);

    const predVecGeo = new THREE.BufferGeometry();
    const predVecLine = new THREE.Line(predVecGeo, new THREE.LineBasicMaterial({ color: 0x000000 }));
    predVecLine.visible = false;
    world.add(predVecLine);

    const predOrb = new THREE.Mesh(
      new THREE.SphereGeometry(0.015, 16, 16),
      new THREE.MeshBasicMaterial({ color: 0x000000 }),
    );
    predOrb.visible = false;
    world.add(predOrb);

    // 3D Paper Cube (simultaneous with multiple faces, shows live OR last-known table position!)
    const paperGroup = new THREE.Group();
    paperGroup.visible = false;
    world.add(paperGroup);

    const paperMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      roughness: 0.88,
      metalness: 0.0,
      flatShading: true,
      transparent: true,
      opacity: 1.0,
    });
    const paperMesh = new THREE.Mesh(new THREE.IcosahedronGeometry(0.026, 0), paperMat);
    paperMesh.castShadow = true;
    paperGroup.add(paperMesh);

    const paperCreaseMat = new THREE.LineBasicMaterial({ color: 0x000000, transparent: true, opacity: 1.0 });
    paperGroup.add(
      new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.IcosahedronGeometry(0.027, 0)), paperCreaseMat),
    );

    const paperRingMat = new THREE.MeshBasicMaterial({
      color: 0x000000,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.65,
    });
    const paperRing = new THREE.Mesh(new THREE.RingGeometry(0.04, 0.045, 32), paperRingMat);
    paperRing.visible = false;
    world.add(paperRing);

    // Pool of up to 4 live 3D face avatars (>= 50% conf; fade smoothly out within 1.0 s max when out of view)
    const faceSlots: FaceSlotVisual[] = [];
    const sphereGeo = new THREE.SphereGeometry(0.078, 24, 18);
    const wireGeo = new THREE.EdgesGeometry(new THREE.IcosahedronGeometry(0.086, 1));
    const eyeGeo = new THREE.SphereGeometry(0.011, 10, 10);

    for (let i = 0; i < MAX_FACES; i++) {
      const group = new THREE.Group();
      group.visible = false;

      const headMat = new THREE.MeshStandardMaterial({
        color: 0x111111,
        roughness: 0.45,
        metalness: 0.08,
        transparent: true,
        opacity: 1.0,
      });
      const head = new THREE.Mesh(sphereGeo, headMat);
      head.castShadow = true;
      group.add(head);

      const wireMat = new THREE.LineBasicMaterial({ color: 0x000000, transparent: true, opacity: 0.35 });
      const wire = new THREE.LineSegments(wireGeo, wireMat);
      group.add(wire);

      const eyeMat = new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 1.0 });
      const leftEye = new THREE.Mesh(eyeGeo, eyeMat);
      leftEye.position.set(-0.025, 0.071, 0.014);
      const rightEye = new THREE.Mesh(eyeGeo, eyeMat);
      rightEye.position.set(0.025, 0.071, 0.014);
      group.add(leftEye, rightEye);

      world.add(group);

      const dropMat = new THREE.LineBasicMaterial({ color: 0x666666, transparent: true, opacity: 0.4 });
      const dropLine = new THREE.Line(new THREE.BufferGeometry(), dropMat);
      dropLine.visible = false;
      world.add(dropLine);

      const floorMat = new THREE.MeshBasicMaterial({
        color: 0x000000,
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 0.5,
      });
      const floorRing = new THREE.Mesh(new THREE.RingGeometry(0.082, 0.09, 36), floorMat);
      floorRing.visible = false;
      world.add(floorRing);

      faceSlots.push({
        group,
        headMat,
        eyeMat,
        wireMat,
        dropLine,
        dropMat,
        floorRing,
        floorMat,
        smoothPos: new THREE.Vector3(),
        initialized: false,
      });
    }

    const ballisticGeo = new THREE.BufferGeometry();
    const ballisticLine = new THREE.Line(ballisticGeo, new THREE.LineBasicMaterial({ color: 0x000000 }));
    ballisticLine.visible = false;
    world.add(ballisticLine);

    const povMat = new THREE.MeshBasicMaterial({ color: 0x000000 });
    const pov1Dot = new THREE.Mesh(new THREE.SphereGeometry(0.013, 14, 14), povMat);
    const pov2Dot = new THREE.Mesh(new THREE.SphereGeometry(0.013, 14, 14), povMat);
    pov1Dot.visible = false;
    pov2Dot.visible = false;
    world.add(pov1Dot, pov2Dot);

    const stereoRayGeo = new THREE.BufferGeometry();
    const stereoRays = new THREE.LineSegments(
      stereoRayGeo,
      new THREE.LineBasicMaterial({ color: 0x555555, transparent: true, opacity: 0.45 }),
    );
    stereoRays.visible = false;
    world.add(stereoRays);

    // Load 7-DoF arm URDF in clean black & white industrial materials
    const manager = new THREE.LoadingManager();
    const stl = new STLLoader(manager);
    const loader = new URDFLoader(manager);

    const matLink = new THREE.MeshStandardMaterial({ color: 0xefefef, roughness: 0.45, metalness: 0.12 });
    const matServo = new THREE.MeshStandardMaterial({ color: 0x161616, roughness: 0.55, metalness: 0.14 });
    const matGripper = new THREE.MeshStandardMaterial({ color: 0x2c2c2c, roughness: 0.48, metalness: 0.16 });
    const matJaw = new THREE.MeshStandardMaterial({ color: 0x0a0a0a, roughness: 0.5, metalness: 0.1 });

    manager.onProgress = (_url, loaded, total) => {
      if (total > 0) setLoadedPct(Math.round((loaded / total) * 100));
    };

    loader.loadMeshCb = (path: string, _mgr: THREE.LoadingManager, done: (mesh: THREE.Object3D, err?: Error) => void) => {
      stl.load(
        path,
        (geo) => {
          geo.computeVertexNormals();
          const fname = path.split('/').pop() ?? '';
          let m = matLink;
          if (/ST3215/i.test(fname)) m = matServo;
          else if (/Gripper_Jaw/i.test(fname)) m = matJaw;
          else if (/Gripper_Base|Gripper_Gear/i.test(fname)) m = matGripper;
          const mesh = new THREE.Mesh(geo, m);
          mesh.castShadow = true;
          mesh.receiveShadow = true;
          done(mesh);
        },
        undefined,
        (err) => done(null as unknown as THREE.Object3D, err instanceof Error ? err : new Error(String(err))),
      );
    };

    let disposed = false;
    loader.load(
      urdfUrl,
      (robot) => {
        if (disposed) return;
        world.add(robot);
        robotRef.current = robot;
        setLoadedPct(100);
      },
      undefined,
      (err) => {
        if (!disposed) setLoadErr(err instanceof Error ? err.message : 'Failed to load URDF');
      },
    );

    const resize = () => {
      const w = Math.max(1, host.clientWidth);
      const h = Math.max(1, host.clientHeight);
      renderer.setSize(w, h);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
    };
    const ro = new ResizeObserver(resize);
    ro.observe(host);
    resize();

    renderer.setAnimationLoop((nowMs) => {
      const snap = snapshotRef.current;
      const robot = robotRef.current;
      const nowSec = Date.now() / 1000;

      if (snap && robot) {
        for (const j of snap.joints) {
          if (j.name === GRIPPER_JOINT) continue;
          if (j.name in robot.joints) robot.setJointValue(j.name, j.q);
        }
        const gear = robot.joints[GRIPPER_JOINT] as URDFJoint | undefined;
        if (gear) {
          const closed = 1 - Math.max(0, Math.min(1, snap.gripper.open));
          const upper = Number(gear.limit?.upper ?? 2.2);
          robot.setJointValue(GRIPPER_JOINT, closed * upper);
        }
        if (snap.ee?.pos) {
          const v = new THREE.Vector3(snap.ee.pos[0], snap.ee.pos[1], snap.ee.pos[2]);
          const pts = trailPtsRef.current;
          if (pts.length === 0 || pts[pts.length - 1].distanceTo(v) > 0.004) {
            pts.push(v);
            if (pts.length > 80) pts.shift();
            trailLineRef.current?.geometry.setFromPoints(pts);
          }
          if (snap.ee.approach) {
            const a = new THREE.Vector3(snap.ee.approach[0], snap.ee.approach[1], snap.ee.approach[2]).normalize();
            camSightGeo.setFromPoints([v, v.clone().addScaledVector(a, 1.25)]);
            camSightLine.visible = true;
          }
        }
      }

      // Collect live >= 50% confidence faces/targets; fade previous heads cleanly to 0 within 1.0 s max
      const validFaces: WorldFace[] = (snap?.world_faces ?? []).filter((f) => {
        if (f.conf < MIN_CONF) return false;
        const age = f.timestamp ? Math.max(f.age_s, nowSec - f.timestamp) : f.age_s;
        return f.live || age < FACE_FADE_SEC;
      });
      if (validFaces.length === 0 && snap?.target_3d?.pos && (snap.target_3d.conf ?? 0.9) >= MIN_CONF) {
        const t3 = snap.target_3d;
        const age = t3.timestamp ? Math.max(0, nowSec - t3.timestamp) : 0;
        if (age < FACE_FADE_SEC) {
          validFaces.push({
            id: 'primary',
            target_type: t3.target_type ?? 'face',
            pos: t3.pos,
            conf: t3.conf ?? 0.9,
            depth_m: t3.depth_m,
            method: t3.method,
            live: age < 0.2,
            primary: true,
            age_s: age,
            timestamp: t3.timestamp ?? nowSec,
            pov1_cam: t3.pov1_cam,
            pov2_cam: t3.pov2_cam,
          });
        }
      }

      let primaryFacePos: THREE.Vector3 | null = null;
      let stereoSource: WorldFace | null = null;

      for (let i = 0; i < MAX_FACES; i++) {
        const slot = faceSlots[i];
        const f = validFaces[i];
        const age = f ? (f.timestamp ? Math.max(f.age_s, nowSec - f.timestamp) : f.age_s) : FACE_FADE_SEC;
        const fade = f ? (f.live ? 1.0 : Math.max(0, 1.0 - age / FACE_FADE_SEC)) : 0;
        if (!f || fade <= 0.02) {
          slot.group.visible = false;
          slot.dropLine.visible = false;
          slot.floorRing.visible = false;
          slot.initialized = false;
          continue;
        }
        const target = new THREE.Vector3(f.pos[0], f.pos[1], Math.max(0.12, f.pos[2]));
        if (!slot.initialized) {
          slot.smoothPos.copy(target);
          slot.initialized = true;
        } else {
          slot.smoothPos.lerp(target, 0.25);
        }

        // Solid jet-black while live; smooth linear fade to zero opacity over <= 1.0 s when target leaves view
        slot.headMat.opacity = (f.primary ? 0.96 : 0.72) * fade;
        slot.eyeMat.opacity = fade;
        slot.wireMat.opacity = (f.live ? 0.25 : 0.55) * fade;
        slot.dropMat.opacity = 0.4 * fade;
        slot.floorMat.opacity = 0.55 * fade;

        slot.group.visible = true;
        slot.group.position.copy(slot.smoothPos);
        slot.group.rotation.set(0, 0, -Math.atan2(-slot.smoothPos.x, -slot.smoothPos.y));

        slot.dropLine.visible = true;
        slot.dropLine.geometry.setFromPoints([
          new THREE.Vector3(slot.smoothPos.x, slot.smoothPos.y, 0.005),
          slot.smoothPos.clone(),
        ]);
        slot.floorRing.visible = true;
        slot.floorRing.position.set(slot.smoothPos.x, slot.smoothPos.y, 0.005);

        if (f.primary || primaryFacePos === null) {
          primaryFacePos = slot.smoothPos.clone();
        }
        if (f.pov1_cam && f.pov2_cam) {
          stereoSource = f;
        }
      }

      // Parabolic ballistic throw arc to primary face
      if (primaryFacePos && snap?.ee?.pos) {
        const p0 = new THREE.Vector3(snap.ee.pos[0], snap.ee.pos[1], snap.ee.pos[2]);
        const mid = p0.clone().lerp(primaryFacePos, 0.5);
        mid.z = Math.max(p0.z, primaryFacePos.z) + Math.min(0.55, 0.2 + p0.distanceTo(primaryFacePos) * 0.18);
        ballisticGeo.setFromPoints(new THREE.QuadraticBezierCurve3(p0, mid, primaryFacePos).getPoints(28));
        ballisticLine.visible = true;
      } else {
        ballisticLine.visible = false;
      }

      // 2-POV stereo rays if active on primary face
      if (stereoSource && stereoSource.pov1_cam && stereoSource.pov2_cam && primaryFacePos) {
        const c1 = new THREE.Vector3(...stereoSource.pov1_cam);
        const c2 = new THREE.Vector3(...stereoSource.pov2_cam);
        pov1Dot.position.copy(c1);
        pov2Dot.position.copy(c2);
        pov1Dot.visible = true;
        pov2Dot.visible = true;
        stereoRayGeo.setFromPoints([c1, primaryFacePos, c2, primaryFacePos]);
        stereoRays.visible = true;
      } else {
        pov1Dot.visible = false;
        pov2Dot.visible = false;
        stereoRays.visible = false;
      }

      // 3D Paper Cube (strictly >= 50% conf when on table, or held/thrown)
      const p3d = snap?.paper_3d;
      const holdingPaper = Boolean(snap?.gripper.holding);
      const paperConfOk = (p3d?.conf ?? 0.9) >= MIN_CONF;
      if (holdingPaper && snap?.ee?.pos) {
        paperMat.opacity = 1.0;
        paperCreaseMat.opacity = 1.0;
        paperGroup.visible = true;
        paperGroup.position.set(snap.ee.pos[0], snap.ee.pos[1], snap.ee.pos[2]);
        paperGroup.rotation.set(nowMs * 0.001, nowMs * 0.0014, 0);
        paperRing.visible = false;
      } else if (p3d?.pos && paperConfOk && (!p3d.timestamp || nowSec - p3d.timestamp < 90)) {
        if (p3d.state === 'thrown' && p3d.timestamp && nowSec - p3d.timestamp < 1.3 && snap?.ee?.pos) {
          const frac = Math.min(1, (nowSec - p3d.timestamp) / 1.1);
          const p0 = new THREE.Vector3(snap.ee.pos[0], snap.ee.pos[1], snap.ee.pos[2]);
          const dest = primaryFacePos ? primaryFacePos.clone() : new THREE.Vector3(0, -1.3, 0.35);
          const mid = p0.clone().lerp(dest, 0.5);
          mid.z = Math.max(p0.z, dest.z) + 0.45;
          paperMat.opacity = 1.0;
          paperCreaseMat.opacity = 1.0;
          paperGroup.position.copy(new THREE.QuadraticBezierCurve3(p0, mid, dest).getPoint(frac));
          paperGroup.visible = true;
          paperRing.visible = false;
        } else if (p3d.state === 'on_table') {
          const isLive = p3d.live !== false && (!p3d.timestamp || nowSec - p3d.timestamp < 2.0);
          paperMat.opacity = isLive ? 1.0 : 0.45;
          paperCreaseMat.opacity = isLive ? 1.0 : 0.65;
          paperRingMat.opacity = isLive ? 0.65 : 0.3;
          paperGroup.visible = true;
          paperGroup.position.set(p3d.pos[0], p3d.pos[1], Math.max(0.026, p3d.pos[2]));
          paperRing.visible = true;
          paperRing.position.set(p3d.pos[0], p3d.pos[1], 0.005);
        } else {
          paperGroup.visible = false;
          paperRing.visible = false;
        }
      } else {
        paperGroup.visible = false;
        paperRing.visible = false;
      }

      // Local SLM predicted next move ghost vector
      const pm = snap?.predicted_move;
      const pmFresh = Boolean(pm?.next_tcp && (!pm.timestamp || nowSec - pm.timestamp < 6.0));
      if (pmFresh && pm && snap?.ee?.pos) {
        const curTcp = new THREE.Vector3(...snap.ee.pos);
        const nxtTcp = new THREE.Vector3(...pm.next_tcp);
        predVecGeo.setFromPoints([curTcp, nxtTcp]);
        predVecLine.visible = true;
        predOrb.position.copy(nxtTcp);
        predOrb.visible = true;
      } else {
        predVecLine.visible = false;
        predOrb.visible = false;
      }

      controls.update();
      renderer.render(scene, camera);
    });

    return () => {
      disposed = true;
      renderer.setAnimationLoop(null);
      ro.disconnect();
      controls.dispose();
      renderer.dispose();
      renderer.domElement.remove();
      robotRef.current = null;
    };
  }, [urdfUrl]);

  useEffect(() => {
    const line = planLineRef.current;
    if (!line) return;
    if (!planPath.length) {
      line.geometry.setFromPoints([]);
      return;
    }
    line.geometry.setFromPoints(planPath.map((p) => new THREE.Vector3(p[0], p[1], p[2])));
  }, [planPath]);

  const facesCount = (snapshot?.world_faces ?? []).filter(
    (f) => f.conf >= MIN_CONF && (f.live || f.age_s < FACE_FADE_SEC),
  ).length;
  const hasPaper =
    Boolean(snapshot?.gripper.holding) ||
    Boolean(snapshot?.paper_3d?.pos && (snapshot.paper_3d.conf ?? 0.9) >= MIN_CONF);

  const poseLabel = snapshot?.folded_rest
    ? 'Parked'
    : snapshot?.activity && snapshot.activity !== 'idle'
      ? snapshot.activity.replace(/_/g, ' ')
      : 'Ready';

  return (
    <div className="twin-wrap" ref={hostRef}>
      <div className="stage-meta">
        <span>
          <strong>{poseLabel}</strong>
        </span>
        <span>
          {facesCount === 0 ? '0 faces' : facesCount === 1 ? '1 face' : `${facesCount} faces`}
          {hasPaper ? ' + paper' : ''}
        </span>
        <span>
          Pan {snapshot ? `${snapshot.pan_deg >= 0 ? '+' : ''}${snapshot.pan_deg.toFixed(0)}°` : '--'}
        </span>
        <span>Grip {snapshot ? `${snapshot.gripper.width_mm.toFixed(0)}mm` : '--'}</span>
        {loadedPct < 100 && !loadErr && <span>Loading {loadedPct}%</span>}
        {loadErr && <strong>{loadErr}</strong>}
      </div>
    </div>
  );
}
