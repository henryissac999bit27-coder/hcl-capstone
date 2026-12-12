Integrated React + TypeScript LLM monitoring dashboard source.
This archive preserves the eight supplied Lovable source files and adds missing support components.
The dashboard currently uses the supplied simulated/sample data; it is not connected to FastAPI/SQLite yet.

To apply:
1. Back up your existing project.
2. Replace the project's src folder with this archive's src folder.
3. Replace vite.config.ts and tsconfig.app.json with the included versions.
4. Ensure package dependencies include: react, react-dom, lucide-react, recharts, clsx, tailwind-merge, class-variance-authority, tailwindcss, @tailwindcss/vite.
5. Run npm install, then npm run dev.

Note: The lightweight Select and Sheet components implement the APIs used by these source files; they are compatibility components, not the full Radix/shadcn implementations.
