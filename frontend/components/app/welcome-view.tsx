import { Button } from '@/components/livekit/button';
import { useState } from 'react';

function ImprovBattleIcon() {
  return (
    <svg
      width="64"
      height="64"
      viewBox="0 0 64 64"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      className="text-fg0 mb-4 size-16"
    >
      <path
        d="M32 8L28 18H18L26 24L22 34L32 28L42 34L38 24L46 18H36L32 8Z"
        fill="currentColor"
        opacity="0.8"
      />
      <path
        d="M15 40C15 40 20 38 22 42C24 46 20 48 20 48M44 40C44 40 39 38 37 42C35 46 39 48 39 48"
        stroke="currentColor"
        strokeWidth="2"
        strokeLinecap="round"
      />
      <path
        d="M24 50C24 50 28 54 32 54C36 54 40 50 40 50"
        stroke="currentColor"
        strokeWidth="2.5"
        strokeLinecap="round"
      />
    </svg>
  );
}

interface WelcomeViewProps {
  onStartCall: () => void;
}

export const WelcomeView = ({
  onStartCall,
  ref,
}: React.ComponentProps<'div'> & WelcomeViewProps) => {
  const [playerName, setPlayerName] = useState('');
  const [showNameInput, setShowNameInput] = useState(false);

  const handleStart = () => {
    if (showNameInput && !playerName.trim()) {
      return; // Don't start without a name if input is shown
    }
    onStartCall();
  };

  const toggleNameInput = () => {
    setShowNameInput(!showNameInput);
  };

  return (
    <div ref={ref}>
      <section className="bg-background flex flex-col items-center justify-center text-center px-4">
        <ImprovBattleIcon />

        <h1 className="text-foreground text-3xl font-bold mb-2">
          Improv Battle
        </h1>

        <p className="text-foreground max-w-prose pt-1 leading-6 font-medium">
          Think fast. Act faster. Face the improv challenge!
        </p>

        <p className="text-muted-foreground max-w-md pt-3 text-sm leading-5">
          Your AI host will throw wild scenarios at you. Your job? Improvise on the spot 
          and entertain. Be creative, be bold, be ridiculous!
        </p>

        <div className="mt-6 flex flex-col items-center gap-3 w-full max-w-md">
          {showNameInput && (
            <input
              type="text"
              placeholder="Your contestant name"
              value={playerName}
              onChange={(e) => setPlayerName(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && playerName.trim()) {
                  handleStart();
                }
              }}
              className="w-64 px-4 py-2 rounded-lg border border-gray-300 focus:outline-none focus:ring-2 focus:ring-blue-500 text-center font-mono"
              autoFocus
            />
          )}

          <Button 
            variant="primary" 
            size="lg" 
            onClick={handleStart} 
            className="w-64 font-mono"
            disabled={showNameInput && !playerName.trim()}
          >
            Start Improv Battle
          </Button>

          {!showNameInput && (
            <button
              onClick={toggleNameInput}
              className="text-muted-foreground text-sm underline hover:text-foreground transition-colors"
            >
              Enter your name (optional)
            </button>
          )}
        </div>

        <div className="mt-8 bg-gray-100 dark:bg-gray-800 rounded-lg p-4 max-w-md">
          <h3 className="font-semibold text-sm mb-2">How it works:</h3>
          <ol className="text-left text-sm space-y-1 text-muted-foreground">
            <li>🎭 The host gives you a wild scenario</li>
            <li>🎤 You improvise your way through it</li>
            <li>🎬 The host reacts and judges your performance</li>
            <li>🔄 Repeat for multiple rounds!</li>
          </ol>
        </div>
      </section>

      <div className="fixed bottom-5 left-0 flex w-full items-center justify-center px-4">
        <p className="text-muted-foreground max-w-prose pt-1 text-xs leading-5 font-normal text-pretty md:text-sm text-center">
          Pro tip: Commit fully to your character. The more ridiculous, the better! 🎪
        </p>
      </div>
    </div>
  );
};